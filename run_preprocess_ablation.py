"""Reconstruct, locally re-read and evaluate the seven paired image conditions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path
import subprocess
from time import monotonic, sleep

import numpy as np
from PIL import Image, ImageOps

from cell_ocr import table_digest
from preprocess_ocr import ARMS, BASE, DIRECT, MANIFEST, validation
from run_benchmark import ROOT, WORDS_SHA256, emit, read_json, sha, write_json
from run_table_ocr import venv_python
from tatr_ocr.benchmark import check_config, ground_truth
from tatr_ocr.candidate_fusion import combine
from tatr_ocr.character_fusion import refine
from tatr_ocr.character_marks import point_candidates
from tatr_ocr.enhanced_benchmark import read_candidates
from tatr_ocr.fusion import FEATURES, fuse
from tatr_ocr.layout_refinement import refine_layout
from tatr_ocr.preprocessing_metrics import hit_counts, raw_metrics
from third_party.tatr import grits


def freeze(cache, out):
    samples = validation(cache)
    if len({s["id"].split("_table_")[0] for s in samples}) != len(samples):
        raise ValueError("Validation contains repeated papers")
    raw = read_json(out / "raw-config.json")
    check_config(raw["ocr"], read_json(cache / "ocr-config.json"))
    check_config(raw["public_manifest"], sha(MANIFEST))
    check_config(raw["worker_sha256"], sha(ROOT / "preprocess_ocr.py"))
    check_config(raw["arms"], list(ARMS))
    provenance = read_json(cache / "words-provenance.json")
    check_config(provenance["archive_sha256"], WORDS_SHA256)
    check_config(set(provenance["files"]), {s["id"] for s in samples})
    pred = read_json(cache / "predict-config.json")
    cell = read_json(cache / "cell-candidates/config.json")
    char = read_json(cache / "character-candidates/config.json")
    manifest_hash = sha(cache / "manifest.json")
    for inputs in (raw["ocr"], pred, cell, char):
        check_config(inputs["manifest_sha256"], manifest_hash)
    check_config((pred["threshold"], raw["ocr"]["scale"], char["budget"]), (.5, 2., 16))
    check_config(pred["pillow"], version("pillow"))
    for stage in (cell, char):
        check_config(stage["model_sha256"], raw["ocr"]["models"][stage["model"]])
        check_config(stage["threads"], raw["ocr"]["threads"])
        check_config(stage["onnxruntime"], raw["versions"]["onnxruntime"])
    check_config(char["pillow"], raw["versions"]["pillow"])
    check_config(cell["rapidocr"], raw["versions"]["rapidocr"])
    check_config(cell["worker_sha256"], sha(ROOT / "cell_ocr.py"))
    check_config(cell["crop_sha256"], sha(ROOT / "tatr_ocr/cell_crop.py"))
    for name, digest in char["source_sha256"].items():
        check_config(sha(ROOT / name), digest)
    files = ["preprocess_local.py", "ablation_ocr.py", "run_preprocess_ablation.py",
             "third_party/tatr/grits.py", "third_party/tatr/postprocess.py"]
    files.extend("tatr_ocr/" + k + ".py" for k in (
        "assignment", "benchmark", "boundary", "candidate_fusion", "cell_metrics",
        "character_marks", "character_fusion", "column_split", "conflict", "fusion",
        "layout_refinement", "preprocessing_metrics", "text_processing"))
    stamp = {"raw": raw, "predict": pred, "cell": cell, "character": char,
             "features": list(FEATURES), "layout_refine": True,
             "words": sha(cache / "words-provenance.json"),
             "versions": {k: version(k) for k in ("pillow", "numpy", "PyMuPDF")},
             "source_sha256": {f: sha(ROOT / f) for f in files}}
    path = out / "pipeline.json"
    if path.exists():
        check_config(read_json(path), stamp)
    else:
        write_json(path, stamp)
    return samples, provenance["files"]


def prepare(job, *, cache, out, arm):
    """Use the same structure objects, image and fusion as the enhanced runner."""
    sample, digest = job
    name = sample["id"]
    fn = name + ".json"
    path = out / "raw" / arm / fn
    check_config(sha(path), digest)
    reading = read_json(path)
    check_config([reading["id"], reading["image_sha256"], reading["arm"], sha(sample["image"])],
                 [name, sample["image_sha256"], arm, sample["image_sha256"]])
    source = reading["source"]
    prediction = cache / "predictions" / fn
    info = {"id": name, "raw": digest, "prediction": sha(prediction), "source": source}
    dest = out / "first" / arm / fn
    if source != arm:
        check_config(reading["tokens"], read_json(out / "raw" / source / fn)["tokens"])
        check_config(info["prediction"], read_json(out / "first" / source / fn)["prediction"])
        write_json(dest, info)
        return
    pred = read_json(prediction)
    check_config(pred["id"], name)
    if pred["current"].get("error"):
        raise ValueError("Invalid frozen TATR prediction for " + name)
    with Image.open(sample["image"]) as image:
        check_config(pred["image_size"], list(image.size))
        check_config(reading["image_size"], list(image.size))
        table = fuse(pred["current"]["objects"], reading["tokens"], .5, features=FEATURES, image=image)
    if arm == BASE:
        check_config(reading["tokens"], read_json(cache / "ocr" / fn)["tokens"])
        check_config(table, read_json(cache / "first-pass" / fn)["table"])
    else:
        check_config(info["prediction"], read_json(out / "first" / BASE / fn)["prediction"])
    write_json(dest, {**info, "table": table})


def finish(sample, cache, out, arm, first, tokens):
    """Recompute every downstream choice. First-stage enhancements never reach crops."""
    fn = sample["id"] + ".json"
    if arm == BASE:
        local = read_candidates(cache / "cell-candidates", sample, first)["candidates"]
        before = combine(first, local)
        rows = read_candidates(cache / "character-candidates", sample, before)["rows"]
    else:
        extra = read_json(out / "local" / arm / fn)
        check_config(extra["id"], sample["id"])
        check_config(extra["inputs"], [sha(out / "first" / arm / fn)] + [
            sha(cache / folder / fn) for folder in ("first-pass", "cell-candidates", "character-candidates")])
        before = combine(first, extra["candidates"])
        check_config(table_digest(before), extra["combined_sha256"])
        rows = extra["rows"]
    with Image.open(sample["image"]) as src:
        image = ImageOps.exif_transpose(src)
        result = refine(before, rows, point_candidates(image, before["cells"]))
        return refine_layout(result, tokens, image)


def reference(sample, cache, out, word_hash, control):
    fn = sample["id"] + ".json"
    path = out / "references" / fn
    if control is None:
        words = cache / "words" / fn
        check_config([sha(words), sha(sample["xml"])], [word_hash, sample["xml_sha256"]])
        truth, stats = ground_truth(sample["xml"], read_json(words))
        cells = [{k: c[k] for k in ("cell_text", "row_nums", "column_nums", "bbox")} for c in truth]
        write_json(path, {"cells": cells, "complex": bool(stats["num_spanning_cells"])})
    else:
        check_config(sha(path), control["reference_sha256"])
    return read_json(path), sha(path)


def score(job, *, cache, out, arm):
    sample, word_hash = job
    name = sample["id"]
    fn = name + ".json"
    first = read_json(out / "first" / arm / fn)
    raw = out / "raw" / arm / fn
    check_config((sha(raw), sha(sample["image"])), (first["raw"], sample["image_sha256"]))
    tokens = read_json(raw)["tokens"]
    source = first["source"]
    dest = out / "results" / arm / fn
    if source != arm:
        # The adaptive choice is made from source pixels before any scoring.
        shared = read_json(out / "results" / source / fn)
        check_config((shared["id"], shared["raw_sha256"]), (name, sha(out / "raw" / source / fn)))
        row = dict(shared, arm=arm, raw_sha256=first["raw"], source=source)
    else:
        table = finish(sample, cache, out, arm, first["table"], tokens)
        predicted = [{k: c[k] for k in ("row_nums", "column_nums", "text")} for c in table["cells"]]
        # All output is fixed before reading reference XML/words, including on resume.
        base = None if arm == BASE else read_json(out / "results" / BASE / fn)
        ref, digest = reference(sample, cache, out, word_hash, base)
        truth = ref["cells"]
        baseline = base["cells"] if base else predicted
        check_config([(c["row_nums"], c["column_nums"]) for c in predicted],
                     [(c["row_nums"], c["column_nums"]) for c in baseline])
        target = np.asarray(grits.cells_to_grid(truth, "cell_text"), dtype=object)
        grid = np.asarray(grits.cells_to_grid(predicted, "text"), dtype=object)
        acc = int(grits.grits_con(target, grid)[0] == 1.)
        check_config(acc, int(np.array_equal(target, grid)))
        row = {"index": sample["index"], "id": name, "arm": arm, "source": source,
               "category": "complex" if ref["complex"] else "simple",
               "raw_sha256": first["raw"], "reference_sha256": digest,
               "cells": predicted, "acc_con": acc, **raw_metrics(truth, tokens),
               **hit_counts(truth, predicted, baseline)}
    write_json(dest, row)
    return row["matched_cells"], row["ocr_exact"], row["acc_con"]


def execute(args):
    cache, out = args.cache.resolve(), args.out.resolve()
    samples, word_hashes = freeze(cache, out)
    with ProcessPoolExecutor(args.workers) as pool:
        for arm in args.arms:
            path = out / "raw" / (arm + ".json")
            limit = monotonic() + args.wait_minutes*60
            if not path.exists():
                emit(f"Waiting for {arm} raw predictions")
            while not path.exists() and monotonic() < limit:
                sleep(10)
            hashes = read_json(path)
            check_config(set(hashes), set(word_hashes))
            opts = dict(cache=cache, out=out, arm=arm)
            jobs = [(s, hashes[s["id"]]) for s in samples]
            for i, _ in enumerate(pool.map(partial(prepare, **opts), jobs), 1):
                if i % 100 == 0:
                    emit(f"{arm} assigned {i}/{len(jobs)}")
            if arm in DIRECT:
                subprocess.run([str(args.ocr_python), "-B", "-u", "-X", "utf8", str(ROOT / "preprocess_local.py"),
                                "--cache", str(cache), "--out", str(out), "--arm", arm,
                                "--workers", str(args.workers)], check=True, cwd=ROOT)
            jobs = [(s, word_hashes[s["id"]]) for s in samples]
            totals = np.zeros(3, dtype=int)
            for i, values in enumerate(pool.map(partial(score, **opts), jobs), 1):
                totals += values
                if i % 100 == 0:
                    emit(f"{arm} scored {i}/{len(jobs)}")
            write_json(out / "results" / (arm + ".json"),
                       {s["id"]: sha(out / "results" / arm / (s["id"]+".json")) for s in samples})
            emit(f"{arm} matched / raw exact / AccCon: {totals.tolist()}")
    freeze(cache, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ocr-python", type=Path, default=venv_python(".venv-ocr-v6"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--wait-minutes", type=int, default=0, help="Per-arm wait for concurrent whole-image OCR")
    execute(p.parse_args())
