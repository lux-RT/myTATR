"""Supplement the frozen native arm with independent cell crops and uncapped views."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import ceil, floor
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image, ImageOps

from cell_ocr import recognizer, table_digest
from character_ocr import CharacterReader
from preprocess_ocr import config, validation
from run_benchmark import ROOT, emit, read_json, sha, write_json
from tatr_ocr.candidate_fusion import combine
from tatr_ocr.cell_crop import _runs
from tatr_ocr.multiscale import VIEWS, enhanced, select_lines


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def paths(native, name):
    return tuple(native / d / "native" / (name + ".json") for d in ("raw", "first", "local"))


def rescue_lines(gray, bounds):
    """Keep faint, isolated marks inside the predicted cell. Do not cross its edges."""
    x0, y0, x1, y1 = bounds
    x, y = max(0, floor(x0)), max(0, floor(y0))
    patch = gray[y:ceil(y1), x:ceil(x1)].copy()
    h, w = patch.shape
    if min(h, w) < 2:
        return []
    ink = patch < 208
    # Blank full-width edge rules, leaving short centred strokes in place.
    rows = (ink.mean(axis=1) >= .85) & (np.minimum(np.arange(h), np.arange(h)[::-1]) < max(1, h*.16))
    cols = (ink.mean(axis=0) >= .85) & (np.minimum(np.arange(w), np.arange(w)[::-1]) < max(1, w*.12))
    patch[rows, :] = patch[:, cols] = 255
    ink = patch < 208
    bands = []
    for lo, hi in _runs(ink.any(axis=1)):
        if bands and lo - bands[-1][1] <= 2:
            bands[-1][1] = hi
        else:
            bands.append([lo, hi])
    if len(bands) > 16:
        return []
    result = []
    for lo, hi in bands:
        block = ink[lo:hi]
        if block.sum() < 2:
            continue
        used = np.flatnonzero(block.any(axis=0))
        l, r = int(used[0]), int(used[-1])+1
        if r-l > 48*max(6, hi-lo):
            continue
        # Include local white space and protect the upper/lower edge of glyphs.
        margin = max(2, round((hi-lo)*.28))
        img = Image.fromarray(patch[lo:hi, l:r])
        img = ImageOps.expand(img, border=(margin, margin + max(0, 7-(hi-lo))//2), fill=255)
        img = img.resize((3*img.width, 3*img.height), Image.Resampling.BICUBIC)
        result.append(([x+l, y+lo, x+r, y+hi], np.asarray(img.convert("RGB"))))
    return result


def fallback(image, table, candidates, read):
    existing = {c["index"]: c["lines"] for c in candidates}
    gray = np.asarray(image.convert("L"))
    requests, batch = [], []
    for i, cell in enumerate(table["cells"]):
        lines = existing.get(i, [])
        if any(v["text"].strip() for v in lines):
            if cell["text"].strip() or min(v["confidence"] for v in lines) >= .90:
                continue
        crops = rescue_lines(gray, cell["bbox"])
        if crops:
            requests.append((i, [box for box, _ in crops]))
            batch.extend(img for _, img in crops)
    if not batch:
        return [], 0
    results = iter(read(batch))
    extra = []
    for i, boxes in requests:
        lines = []
        for box in boxes:
            word, confidence = next(results)
            require(0 <= confidence <= 1, "Bad confidence")
            lines.append({"bbox": box, "text": word.strip(), "confidence": float(confidence)})
        old = existing.get(i, [])
        prev = min((v["confidence"] for v in old if v["text"].strip()), default=-1)
        if any(v["text"] for v in lines) and min(v["confidence"] for v in lines) > prev:
            extra.append({"index": i, "lines": lines})
    require(next(results, None) is None, "Unexpected extra cell result")
    return extra, len(requests)


def replace_local(candidates, extra):
    by_id = {c["index"]: c for c in candidates + extra}
    return [by_id[i] for i in sorted(by_id)]


def remaining_views(selected, frozen, read):
    """Preserve the existing 16 results exactly, including their model batch context."""
    pending, tasks = [], []
    seen = set(frozen)
    for index, priority, crops in selected:
        if index in seen:
            continue
        seen.add(index)
        rows = []
        for box, crop in crops:
            row = {"bbox": box}
            for v in VIEWS:
                tasks.append((row, v, enhanced(crop, v)))
            rows.append(row)
        pending.append({"index": index, "priority": priority, "lines": rows})
    if tasks:
        for (row, v, _), result in zip(tasks, read([t[-1] for t in tasks]), strict=True):
            row[v] = result
    return pending


def review_orders(image, before, expanded, original):
    n = len(before["cells"])
    standard = select_lines(image, before, n)
    changed = select_lines(image, expanded, n) if before != expanded else standard
    def order(items):
        return [[i, p] for i, p, _ in items]
    require(order(standard[:16]) == [[r["index"], r["priority"]] for r in original], "Baseline priority drift")
    return {"normal": order(standard), "expanded": order(changed)}, standard + changed


def assemble(first, local, extra, expand, uncapped):
    candidates = local["candidates"]
    if expand:
        candidates = replace_local(candidates, extra["rescue"])
    before = combine(first, candidates)
    order = extra["order"]["expanded" if expand else "normal"]
    by_id = {r["index"]: r for r in local["rows"] + extra["views"]}
    chosen = order if uncapped else order[:16]
    rows = [dict(by_id[i], priority=priority) for i, priority in chosen]
    return before, rows


def initialize(threads):
    global CELL, CHAR
    CELL = recognizer(threads)
    CHAR = CharacterReader(ROOT / "models/ocr-v6/PP-OCRv6_rec_small.onnx", threads)


def infer(sample, *, native, out):
    name = sample["id"]
    raw, first_path, local_path = paths(native, name)
    src = [sha(p) for p in (raw, first_path, local_path)]
    dest = out / "extra" / (name + ".json")
    if dest.exists():
        previous = read_json(dest)
        require(previous["id"] == name and previous["source"] == src, name)
        return
    require(sha(sample["image"]) == sample["image_sha256"], name)
    stage, local = read_json(first_path), read_json(local_path)
    require(stage["id"] == local["id"] == name and stage["raw"] == src[0] and local["inputs"][0] == src[1], name)
    first = stage["table"]
    with Image.open(sample["image"]) as img:
        image = ImageOps.exif_transpose(img)
    before = combine(first, local["candidates"])
    require(table_digest(before) == local["combined_sha256"], name)
    rescue, requested = fallback(image, first, local["candidates"], CELL)
    expanded = combine(first, replace_local(local["candidates"], rescue)) if rescue else before
    order, selected = review_orders(image, before, expanded, local["rows"])
    views = remaining_views(selected, [r["index"] for r in local["rows"]], CHAR)
    obj = {"id": name, "source": src, "rescue_requested": requested, "rescue": rescue, "views": views,
           "order": order, "expanded_hash": table_digest(expanded)}
    write_json(dest, obj)


def run(cache, native, out, workers):
    samples = validation(cache)
    settings = config(cache)
    require(settings == read_json(native / "raw-config.json"), "Incorrect pinned models or runtime")
    require(read_json(native / "pipeline.json")["character"]["budget"] == 16, "Expected budget=16")
    receipt = {"config": settings, "script": sha(__file__), "source": sha(native / "pipeline.json"),
               "raw": sha(native / "raw/native.json")}
    stamp = out / "extra-config.json"
    if stamp.exists():
        require(read_json(stamp) == receipt, "Stale OCR run")
    else:
        require(not out.exists() or not any(out.iterdir()), "Choose a fresh output folder")
        write_json(stamp, receipt)
    start = monotonic()
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(settings["ocr"]["threads"],)) as pool:
        for i, _ in enumerate(pool.map(partial(infer, native=native, out=out), samples), 1):
            if i == 1 or i % 25 == 0:
                emit(f"Local OCR {i}/{len(samples)} in {monotonic()-start:.1f}s")
    write_json(out / "extra.json", {s["id"]: sha(out / "extra" / (s["id"]+".json")) for s in samples})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "native", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
