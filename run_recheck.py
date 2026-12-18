"""Score OCR coverage, symbol rules and fusion against the frozen original-size arm."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from cell_ocr import table_digest
from preprocess_report import read_public
from recheck_ocr import assemble, paths, replace_local, require
from run_benchmark import ROOT, emit, read_json, sha, write_json
from run_preprocess_ablation import freeze
from tatr_ocr.character_fusion import refine
from tatr_ocr.character_marks import point_candidates
from tatr_ocr.layout_refinement import refine_layout
from tatr_ocr.preprocessing_metrics import compact, hit_counts, raw_metrics
from tatr_ocr.recheck_rules import apply_rules, evidence
from tatr_ocr.table_diagnostics import diagnose
from third_party.tatr import grits

PUBLIC = ROOT / "docs/ocr-preprocessing"


def check_baseline_settings(pipeline, public):
    # freeze() already binds each local stage to the same manifest, then checks
    # all ordered IDs, image and XML digests against the shared validation list.
    # The local manifest itself includes absolute paths that vary across machines.
    def portable(d):
        return {k: portable(v) if isinstance(v, dict) else v
                for k, v in d.items() if k != "manifest_sha256"}

    require(portable(pipeline) == portable({k: public[k] for k in pipeline}), "Wrong baseline")


def source_records(cache, native, out):
    samples, words = freeze(cache, native)
    config = read_json(out / "extra-config.json")
    require(config["script"] == sha(ROOT / "recheck_ocr.py"), "Changed OCR code")
    require(config["source"] == sha(native / "pipeline.json"), "Native configuration changed")
    require(config["config"] == read_json(native / "raw-config.json"), "OCR configuration changed")
    require(config["raw"] == sha(native / "raw/native.json"), "Native inputs changed")
    expected = read_json(PUBLIC / "config.json")
    check_baseline_settings(read_json(native / "pipeline.json"), expected)
    require(sha(PUBLIC / "metrics.csv") == expected["metrics_sha256"], "Baseline CSV drift")
    rows = {r["id"]: r for r in read_public(PUBLIC) if r["arm"] == "native"}
    hashes = [read_json(p) for p in (native/"raw/native.json", native/"results/native.json", out/"extra.json")]
    require(all(set(h) == set(rows) == set(words) for h in hashes), "Missing or duplicate predictions")
    names = ["recheck_ocr.py", "run_recheck.py", "recheck_plan.py", "tatr_ocr/recheck_rules.py",
             "tatr_ocr/context_consistency.py", "tatr_ocr/table_diagnostics.py", "preprocess_report.py"]
    info = {"baseline_arm": "native", "whole_image_scale": 1,
            "extra": config, "additional_predictions": sha(out / "extra.json"),
            "native_results": sha(native / "results/native.json"), "baseline_csv": expected["metrics_sha256"],
            "code": {s: sha(ROOT / s) for s in names}}
    stamp = out/"experiment.json"
    if stamp.exists():
        require(read_json(stamp) == info, "Changed source. Start a new scoring run.")
    else:
        write_json(stamp, info)
    return [(s, rows[s["id"]], [h[s["id"]] for h in hashes], words[s["id"]]) for s in samples]


def predict(first, local, extra, tokens, image, recipes):
    """Build only from the original image and predictions. No XML or reference words."""
    memo = {}
    results = {}
    gray = np.asarray(image.convert("L"))
    for name, recipe in recipes.items():
        settings = ("B" in recipe, "C" in recipe)
        expand, unlimited = settings
        if settings not in memo:
            prior, rows = assemble(first, local, extra, expand, unlimited)
            digest = extra["expanded_hash"] if expand else local["combined_sha256"]
            require(table_digest(prior) == digest, "Candidate replay mismatch")
            cells = local["candidates"]
            if expand:
                cells = replace_local(cells, extra["rescue"])
            fixed = refine(prior, rows, point_candidates(image, prior["cells"]))
            layout = refine_layout(fixed, tokens, image)
            memo[settings] = (layout["cells"], evidence(cells, rows), len(cells), len(rows))
        cells, obs, count, reviewed = memo[settings]
        final, actions = apply_rules(cells, obs, gray, recipe)
        results[name] = {"texts": [c["text"] for c in final], "actions": actions, "recipe": recipe,
                         "local_cells": count, "reviewed": reviewed,
                         "rescanned": extra["rescue_requested"] if expand else 0,
                         "retained": len(extra["rescue"]) if expand else 0}
    return results


def scoring(truth, base, predicted, initial, expected):
    """Every changed content grid gets an official check. Reuse only identical grids."""
    target = grits.cells_to_grid(truth, "cell_text")
    cache = {tuple(c["text"] for c in base): expected["acc_con"]}
    for r in predicted.values():
        key = tuple(r["texts"])
        cells = [dict(c, text=t) for c, t in zip(base, key, strict=True)]
        grid = grits.cells_to_grid(cells, "text")
        if key not in cache:
            cache[key] = int(grits.grits_con(np.asarray(target, dtype=object), np.asarray(grid, dtype=object))[0] == 1.)
        require(cache[key] == int(grid == target), "Content mismatch")
        exact = cache[key]
        r.update(acc_con=exact, ocr_exact=initial["ocr_exact"], ocr_exact_cells=initial["ocr_exact_cells"],
                 changed=sum(c["text"] != t for c, t in zip(base, key, strict=True)),
                 **hit_counts(truth, cells, base), **diagnose(truth, cells, exact))
        r["trimmed_grid"] = int([[compact(str(t)) for t in row] for row in grid] ==
                                [[compact(str(t)) for t in row] for row in target])
        if r["same_layout"]:
            expected_text = {(tuple(sorted(c["row_nums"])), tuple(sorted(c["column_nums"]))): c["cell_text"]
                             for c in truth}
            r["wrong_cells"] = sum(
                c["text"] != expected_text[tuple(sorted(c["row_nums"])), tuple(sorted(c["column_nums"]))]
                for c in cells)
        else:
            r["wrong_cells"] = -1
        require(r["strict_table"] == exact * r["same_layout"], "Strict-grid mismatch")
        require(r["matched_cells"] - expected["matched_cells"] == r["fixed"] - r["broken"], "Transition mismatch")
    return predicted


def evaluate(job, *, cache, native, out, plan=None):
    from recheck_plan import fold
    sample, expected, hashes, words = job
    name = sample["id"]
    fn = name + ".json"
    raw_path, first_path, local_path = paths(native, name)
    base_path = native / "results/native" / fn
    extra_path = out / "extra" / fn
    require([sha(raw_path), sha(base_path), sha(extra_path)] == hashes, name)
    require(sha(sample["image"]) == sample["image_sha256"], name)
    extra = read_json(extra_path)
    require(extra["source"] == [hashes[0], sha(first_path), sha(local_path)], name)
    raw, first, local = map(read_json, (raw_path, first_path, local_path))
    require(all(r["id"] == name for r in (raw, first, local, extra)), name)
    require(first["raw"] == hashes[0] and local["inputs"][0] == extra["source"][1], name)
    if plan is None:
        recipes = {k: ("" if k == "A" else k) for k in "ABCDEF"}
        phase = "single"
    else:
        recipes = {"G": plan["full"], "held": plan["folds"][fold(sample["index"])]}
        phase = "combined"
    with Image.open(sample["image"]) as src:
        image = ImageOps.exif_transpose(src)
    results = predict(first["table"], local, extra, raw["tokens"], image, recipes)
    # Consult targets only once the recipe outputs have been fixed.
    previous = read_json(base_path)
    ref_file = native / "references" / fn
    require(sha(ref_file) == previous["reference_sha256"] and sha(cache / "words" / fn) == words, name)
    require(sha(sample["xml"]) == sample["xml_sha256"] and previous["raw_sha256"] == hashes[0], name)
    ref = read_json(ref_file)
    truth, base = ref["cells"], previous["cells"]
    require([(c["row_nums"], c["column_nums"]) for c in base] ==
            [(c["row_nums"], c["column_nums"]) for c in first["table"]["cells"]], name)
    require(("complex" if ref["complex"] else "simple") == expected["category"], name)
    initial = raw_metrics(truth, raw["tokens"])
    require(all(expected[k] == v for k, v in initial.items()), name)
    scoring(truth, base, results, initial, expected)
    if "A" in results:
        a = results["A"]
        require(a["texts"] == [c["text"] for c in base], name)
        # The previous report's transitions were relative to 2x, here A is the control.
        require(all(a[k] == expected[k] for k in (a.keys() & expected.keys()) - {"fixed", "broken"}), name)
        require(a["fixed"] == a["broken"] == a["changed"] == 0, name)
    else:
        single = read_json(out/"single"/fn)["arms"]
        for arm in results.values():
            if len(arm["recipe"]) <= 1:
                require(arm == single[arm["recipe"] or "A"], name)
    record = {"index": sample["index"], "id": name, "category": expected["category"],
              "source": hashes, "arms": results}
    write_json(out / phase / fn, record)
    return {arm: (r["acc_con"], r["matched_cells"]) for arm, r in results.items()}


def execute(cache, native, out, workers):
    from recheck_plan import choose
    jobs = source_records(cache, native, out)
    with ProcessPoolExecutor(workers) as pool:
        plan = None
        for phase in ("single", "combined"):
            tasks = partial(evaluate, cache=cache, native=native, out=out, plan=plan)
            rows = []
            for i, scores in enumerate(pool.map(tasks, jobs), 1):
                rows.append(scores)
                if i == 1 or i % 50 == 0:
                    emit(f"{phase} {i}/{len(jobs)}")
            write_json(out / (phase + ".json"), {
                s["id"]: sha(out / phase / (s["id"]+".json")) for s, *_ in jobs})
            for arm in rows[0]:
                emit(f"{arm} AccCon / matched: {np.sum([r[arm] for r in rows], axis=0).tolist()}")
            if phase == "single":
                plan = choose(rows)
                write_json(out / "recipes.json", plan)
                emit(f"Combined recipes: {plan}")
    source_records(cache, native, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "native", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    execute(**vars(p.parse_args()))
