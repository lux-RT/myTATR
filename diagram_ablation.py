"""Recompute the ten diagram variants from TATR objects and raw Small/Medium reads."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image, ImageOps

from cell_ocr import recognizer
from character_ocr import CharacterReader
from enhance_stages import checked, source_hashes
from recheck_ocr import fallback, remaining_views, replace_local, review_orders
from run_benchmark import ROOT, read_json, sha, write_json
from run_specialist import reconcile
import specialist_predict as specialist
from specialist_fusion import resolve
from specialist_read import WEIGHTS
from specialist_strokes import update
from table_readout import check, settings
from tatr_ocr.candidate_fusion import combine
from tatr_ocr.cell_crop import recognize_cells
from tatr_ocr.character_fusion import refine
from tatr_ocr.character_marks import point_candidates
from tatr_ocr.fusion import FEATURES, fuse
from tatr_ocr.layout_refinement import refine_layout
from tatr_ocr.multiscale import read_views
from tatr_ocr.recheck_rules import apply_rules, evidence
from tatr_ocr.table_enhancer import enhance

ARMS = ("full", "conflict", "assignment", "text", "boundary",
        "local", "context", "character", "layout", "dual")
INPUTS = ("structure", "readout", "medium")


def initialize(threads):
    global CELL, CHAR
    specialist.initialize(ROOT/"specialist_model")
    CELL = recognizer(threads)
    CHAR = CharacterReader(ROOT/"models/ocr-v6/PP-OCRv6_rec_small.onnx", threads)


def cached(reader):
    """Per image only. Width padding depends on every member of the ordered batch."""
    seen = {}

    def read(patches):
        key = tuple((a.shape, a.dtype.str, sha256(a.tobytes()).digest())
                    for a in map(np.asarray, patches))
        if key not in seen:
            seen[key] = list(reader(patches))
            check(len(seen[key]) == len(patches), "Incomplete OCR batch")
        return seen[key]
    return read


def character_batches(reader):
    """Mirror CharacterReader's stable sort and six-patch batch boundaries exactly."""
    read = cached(reader)

    def run(patches):
        order = sorted(range(len(patches)), key=lambda i: ceil(48*patches[i].width/patches[i].height))
        result = [None]*len(order)
        for start in range(0, len(order), 6):
            indices = order[start:start + 6]
            values = read([patches[i] for i in indices])
            for i, value in zip(indices, values, strict=True):
                result[i] = value
        return result
    return run


def review(image, first, tokens, omitted, cell, char):
    """Same stages as table_enhance_worker.finish, with one optional omission."""
    policy = "confidence" if omitted == "context" else "context"
    local = [] if omitted == "local" else recognize_cells(image, first, cell)
    before = combine(first, local, policy=policy)
    rescue = [] if omitted == "local" else fallback(image, first, local, cell)[0]
    candidates = replace_local(local, rescue)
    prior = combine(first, candidates, policy=policy) if rescue else before
    rows, fixed = [], prior
    if omitted != "character":
        original = read_views(image, before, char)
        order, selected = review_orders(image, before, prior, original)
        added = remaining_views(selected, [r["index"] for r in original], char)
        by_id = {r["index"]: r for r in original + added}
        rows = [dict(by_id[i], priority=p) for i, p in order["expanded"]]
        fixed = refine(prior, rows, point_candidates(image, prior["cells"]))
    layout = fixed if omitted == "layout" else refine_layout(fixed, tokens, image)
    cells, _ = apply_rules(layout["cells"], evidence(candidates, rows),
                           np.asarray(image.convert("L")), "BCDE")
    return dict(layout, cells=cells)


def readings(image, geometry, raw, medium, cell):
    small = enhance(image, geometry, raw, cell)
    merged = resolve(image, geometry, small, medium, specialist.GLYPHS, specialist.TERMS)
    update(merged, image, geometry, specialist.GLYPHS, specialist.STYLE)
    return small["tokens"], merged["tokens"] if merged["changes"] else None


def variants(image, grid, raw, medium):
    cell, char = cached(CELL), character_batches(CHAR)
    objects = grid["objects"]
    normal = readings(image, grid["geometry"], raw, medium, cell)
    # Conflict repair also runs on the provisional empty grid before Small enhancement.
    blank = fuse(objects, [])["cells"]
    unrepaired = [{k: c[k] for k in ("bbox", "row_nums", "column_nums", "column header")}
                  for c in blank]
    changed = unrepaired != grid["geometry"]
    results = {}

    def assign(tokens, features):
        return fuse(objects, tokens, .5, features=features, image=image)

    def finish(base, prior, alternative):
        return reconcile(base, prior, alternative)[0] if alternative is not None else prior

    tokens, merged = normal
    first = assign(tokens, FEATURES)
    other = assign(merged, FEATURES) if merged is not None else None
    small = review(image, first, tokens, "full", cell, char)
    results["full"] = finish(first, small, other)
    results["dual"] = small
    for arm in ("local", "context", "character", "layout"):
        prior = review(image, first, tokens, arm, cell, char)
        results[arm] = finish(first, prior, other)
    for arm in FEATURES:
        features = tuple(f for f in FEATURES if f != arm)
        pair = readings(image, unrepaired, raw, medium, cell) if arm == "conflict" and changed else normal
        base = assign(pair[0], features)
        # Reuse only when all inputs to the entire downstream function are identical.
        prior = (small if pair is normal and base["cells"] == first["cells"]
                 else review(image, base, pair[0], arm, cell, char))
        alternative = assign(pair[1], features) if pair[1] is not None else None
        results[arm] = finish(base, prior, alternative)
    return {name: [[c["row_nums"], c["column_nums"], c["text"]] for c in results[name]["cells"]]
            for name in ARMS}


def predict(task, *, base, medium, out):
    sample, hashes = task
    name = sample["id"]
    dest = out/"predictions"/(name+".json.gz")
    check(sha(sample["image"]) == sample["image_sha256"], name)
    if dest.exists():
        data = json.loads(gzip.decompress(dest.read_bytes()))
        check(data["id"] == name and data["inputs"] == hashes and tuple(data["arms"]) == ARMS, name)
    else:
        sources = [checked(medium if k == "medium" else base, k, name, hashes[k]) for k in INPUTS]
        with Image.open(sample["image"]) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        check(all(s["image_sha256"] == sample["image_sha256"] and
                  s["image_size"] == list(image.size) for s in sources), name)
        data = dict(id=name, inputs=hashes, arms=variants(image, *sources))
        payload = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(payload, compresslevel=3, mtime=0))
        tmp.replace(dest)
    return name, sha(dest)


def inputs(base, medium, threads):
    samples = read_json(base/"images.json")["samples"]
    images = {s["id"]: s["image_sha256"] for s in samples}
    check(len(images) == len(samples) == 1000, "Expected 1,000 unique tables")
    small_cfg = read_json(base/"readout-config.json")
    med_cfg = read_json(medium/"medium-config.json")
    check(all(small_cfg[k] == v for k, v in settings(threads).items()), "Changed Small reader")
    check(med_cfg["weights"] == WEIGHTS and med_cfg["reader"] == sha(ROOT/"specialist_read.py"),
          "Changed Medium reader")
    check(small_cfg["images"] == med_cfg["images"] == images, "Unpaired OCR inputs")
    paths = {k: (medium if k == "medium" else base)/(k+".json") for k in INPUTS}
    hashes = {k: read_json(path) for k, path in paths.items()}
    check(all(set(d) == set(images) for d in hashes.values()), "Incomplete OCR or TATR inputs")
    sources = source_hashes()
    sources.update({k: sha(ROOT/k) for k in (*specialist.SOURCES, "diagram_ablation.py")})
    config = dict(arms=list(ARMS), threads=threads, sources=sources,
                  local_model=small_cfg["models"], provider=med_cfg["provider"],
                  small_config=sha(base/"readout-config.json"), medium_config=sha(medium/"medium-config.json"),
                  model={k: sha(ROOT/"specialist_model"/k) for k in specialist.MODEL_FILES},
                  inputs={k: sha(path) for k, path in paths.items()})
    return config, [(s, {k: d[s["id"]] for k, d in hashes.items()}) for s in samples]


def run(base, medium, out, workers, threads):
    config, tasks = inputs(base, medium, threads)
    stamp = out/"run.json"
    if stamp.exists():
        check(read_json(stamp) == config, "Inputs or code changed. Use a fresh output directory.")
    else:
        check(not (out/"predictions").exists(), "Missing run stamp")
        write_json(stamp, config)
    (out/"predictions").mkdir(exist_ok=True)
    start = monotonic()
    fn = partial(predict, base=base, medium=medium, out=out)
    hashes = {}
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(threads,)) as pool:
        for i, (name, digest) in enumerate(pool.map(fn, tasks), 1):
            hashes[name] = digest
            if i in (1, 5, 10, len(tasks)) or i % 25 == 0:
                print(f"{i}/{len(tasks)} tables x {len(ARMS)} arms, {monotonic()-start:.1f}s", flush=True)
    check(len(hashes) == len(tasks), "Missing tables")
    receipt = out/"predictions.json"
    if receipt.exists():
        check(read_json(receipt) == hashes, "Sealed predictions changed")
    else:
        write_json(receipt, hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "medium", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    run(**vars(parser.parse_args()))
