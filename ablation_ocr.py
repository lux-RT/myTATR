"""OCR-only worker for paired cell ablation. No reference annotations or scores."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from cell_ocr import recognizer, table_digest
from character_ocr import CharacterReader
from run_benchmark import ROOT, read_json, sha, write_json
from tatr_ocr.candidate_fusion import combine
from tatr_ocr.cell_crop import recognize_cells
from tatr_ocr.multiscale import VIEWS, read_views, select_lines


class BatchCache:
    """Match whole batches including their order and padding context, within one image."""

    def __init__(self, reader, kind, counts):
        self.reader, self.kind, self.counts = reader, kind, counts
        self.cache = {}

    def __call__(self, patches, frozen=None):
        if self.kind == "cell":
            # Pinned RapidOCR sorts by aspect ratio, six lines per batch.
            order = np.argsort([p.shape[1] / p.shape[0] for p in patches]).tolist()
        else:
            order = sorted(range(len(patches)), key=lambda i: ceil(48*patches[i].width/patches[i].height))
        if frozen is not None and len(patches) != len(frozen):
            raise ValueError("Frozen line count differs")
        result = [None] * len(patches)
        for start in range(0, len(order), 6):
            indices = order[start:start+6]
            batch = [patches[i] for i in indices]
            key = tuple((np.asarray(p).shape, sha256(p.tobytes()).digest()) for p in batch)
            if frozen is not None:
                values = [frozen[i] for i in indices]
                if self.cache.setdefault(key, values) != values:
                    raise ValueError("Conflicting frozen OCR batch")
                label = "frozen"
            elif key in self.cache:
                values = self.cache[key]
                label = "reused"
            else:
                values = self.cache[key] = list(self.reader(batch))
                label = "new"
            self.counts[self.kind + "_" + label] += len(indices)
            for index, value in zip(indices, values, strict=True):
                result[index] = value
        return result


def plain_rows(image, table, reader, budget):
    """Keep cell selection, line segmentation and the reader; omit both image enhancements."""
    jobs = select_lines(image, table, budget)
    lines = [line for _, _, group in jobs for _, line in group]
    predictions = iter(reader(lines)) if lines else iter(())
    return [{"index": i, "priority": priority,
             "lines": [{"bbox": box, "plain": next(predictions)} for box, _ in group]}
            for i, priority, group in jobs]


def build(image, data, cells, chars, cell_reader, char_reader, budget):
    counts = Counter()
    local = BatchCache(cell_reader, "cell", counts)
    character = BatchCache(char_reader, "character", counts)
    first = data["full"]
    old = cells["candidates"]
    cached = [(line["text"], line["confidence"]) for row in old for line in row["lines"]]
    if recognize_cells(image, first, lambda x: local(x, cached)) != old:
        raise ValueError("Cached cell crops differ from reconstructed lines")
    base = combine(first, old)
    rows = chars["rows"]
    cached = [line[v] for row in rows for line in row["lines"] for v in VIEWS]
    if read_views(image, base, lambda x: character(x, cached), budget) != rows:
        raise ValueError("Cached character crops differ from reconstructed lines")
    plain = plain_rows(image, base, char_reader, budget)
    counts["plain_new"] = sum(len(r["lines"]) for r in plain)
    variants = {}
    for key, table in {**data["variants"], "local": first, "context": first}.items():
        if key == "local":
            candidates = []
        elif key == "context" or [c["bbox"] for c in table["cells"]] == [c["bbox"] for c in first["cells"]]:
            candidates = old
        else:
            candidates = recognize_cells(image, table, local)
        after = combine(table, candidates, policy="confidence" if key == "context" else "context")
        updated = read_views(image, after, character, budget)
        variant = {"table_sha256": table_digest(after)}
        if candidates != old:
            variant["candidates"] = candidates
        if updated != rows:
            variant["rows"] = updated
        variants[key] = variant
    return {"plain": plain, "variants": variants, "counts": dict(counts)}


def run(work, cells, chars, start, stride):
    specs = read_json(work / "inputs-config.json")
    cell, char = specs["cell"], specs["character"]
    model = ROOT / "models/ocr-v6" / char["model"]
    if (sha(model) != char["model_sha256"] or version("rapidocr") != cell["rapidocr"]
            or version("onnxruntime") != char["onnxruntime"] or version("onnxruntime") != cell["onnxruntime"]
            or version("pillow") != char["pillow"]):
        raise ValueError("OCR model or runtime differs from the frozen run")
    samples = read_json(work / "selection.json")[start::stride]
    script = sha(__file__)
    cell_reader = char_reader = None
    for index, s in enumerate(samples, 1):
        fn = s["id"] + ".json"
        path = work / "extra" / fn
        stamp = {"id": s["id"], "inputs_sha256": s["inputs_sha256"], "worker_sha256": script}
        if path.exists():
            saved = read_json(path)
            if any(saved[k] != v for k, v in stamp.items()):
                raise ValueError(f"Changed candidate inputs for {fn}")
            continue
        if cell_reader is None:
            cell_reader = recognizer(cell["threads"])
            char_reader = CharacterReader(model, char["threads"])
        inputs = work / "inputs" / fn
        if sha(inputs) != s["inputs_sha256"] or sha(s["image"]) != s["image_sha256"]:
            raise ValueError(f"Changed image or first pass for {fn}")
        data = read_json(inputs)
        if data["hashes"][2:] != [sha(cells / fn), sha(chars / fn)]:
            raise ValueError(f"Candidate file changed for {fn}")
        with Image.open(s["image"]) as source:
            extra = build(ImageOps.exif_transpose(source), data, read_json(cells / fn),
                          read_json(chars / fn), cell_reader, char_reader, char["budget"])
        write_json(path, {**stamp, **extra})
        if index == 1 or index % 25 == 0 or index == len(samples):
            print(f"Supplemental OCR worker {start+1}/{stride}: {index}/{len(samples)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cells", "chars"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.start < args.stride:
        parser.error("Expected 0 <= start < stride")
    run(args.work, args.cells, args.chars, args.start, args.stride)
