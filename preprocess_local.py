"""Rebuild the local OCR candidates after each different whole-image reading."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from PIL import Image, ImageOps

from ablation_ocr import BatchCache
from cell_ocr import recognizer, table_digest
from character_ocr import CharacterReader
from preprocess_ocr import DIRECT, config, validation
from run_benchmark import ROOT, emit, read_json, sha, write_json
from tatr_ocr.candidate_fusion import combine
from tatr_ocr.cell_crop import recognize_cells
from tatr_ocr.multiscale import VIEWS, read_views


def initialize(threads):
    global CELL_READER, CHAR_READER
    CELL_READER = recognizer(threads)
    CHAR_READER = CharacterReader(ROOT / "models/ocr-v6/PP-OCRv6_rec_small.onnx", threads)


def reread(sample, *, cache, out, arm, verify):
    fn = sample["id"] + ".json"
    first = out / "first" / arm / fn
    # Short images in the strip arm are exact aliases of the control.
    data = read_json(first)
    if data["source"] != arm:
        return
    dest = out / "local" / arm / fn
    control = [cache / folder / fn for folder in ("first-pass", "cell-candidates", "character-candidates")]
    hashes = [sha(f) for f in (first, *control)]
    if dest.exists() and not verify:
        if read_json(dest)["inputs"] != hashes:
            raise ValueError("Changed crops or candidates for " + fn)
        return
    if sha(sample["image"]) != sample["image_sha256"]:
        raise ValueError("Changed original image " + fn)
    original, cells, chars = map(read_json, control)
    if not all(r["id"] == sample["id"] for r in (original, cells, chars, data)):
        raise ValueError("Incorrect candidate ID for " + fn)
    with Image.open(sample["image"]) as raw:
        image = ImageOps.exif_transpose(raw)
    counts = Counter()
    local = BatchCache(CELL_READER, "cell", counts)
    lattice = BatchCache(CHAR_READER, "character", counts)

    # Seed only full, byte-identical six-line batches, including padding context.
    base = original["table"]
    old = cells["candidates"]
    prior = combine(base, old)
    for table, record in ((base, cells), (prior, chars)):
        if record["image_sha256"] != sample["image_sha256"] or record["table_sha256"] != table_digest(table):
            raise ValueError("Control input changed for " + fn)
    frozen = [(line["text"], line["confidence"]) for row in old for line in row["lines"]]
    if recognize_cells(image, base, lambda x: local(x, frozen)) != old:
        raise ValueError("Mismatched control cell crops for " + fn)
    rows = chars["rows"]
    frozen = [line[v] for row in rows for line in row["lines"] for v in VIEWS]
    if read_views(image, prior, lambda x: lattice(x, frozen)) != rows:
        raise ValueError("Mismatched control character crops for " + fn)

    table = data["table"]
    candidates = recognize_cells(image, table, local)
    combined = combine(table, candidates)
    updated = read_views(image, combined, lattice)
    if verify or sample["index"] in (1, 501, 1000):
        if (recognize_cells(image, table, CELL_READER) != candidates
                or read_views(image, combined, CHAR_READER) != updated):
            raise ValueError("Full uncached local replay differs for " + fn)
    result = {"id": sample["id"], "inputs": hashes, "candidates": candidates,
              "combined_sha256": table_digest(combined), "rows": updated, "counts": dict(counts)}
    if dest.exists():
        if read_json(dest) != result:
            raise ValueError("Saved local result differs for " + fn)
    else:
        write_json(dest, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--arm", choices=DIRECT, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--verify", action="store_true", help="Check every batch against full local inference")
    args = parser.parse_args()
    settings = read_json(args.out / "raw-config.json")
    if settings != config(args.cache):
        raise ValueError("Whole-image OCR environment changed")
    samples = validation(args.cache)
    task = partial(reread, cache=args.cache, out=args.out, arm=args.arm, verify=args.verify)
    with ProcessPoolExecutor(args.workers, initializer=initialize,
                             initargs=(settings["ocr"]["threads"],)) as pool:
        for i, _ in enumerate(pool.map(task, samples), 1):
            if i % 25 == 0 or i == 1:
                emit(f"{args.arm} local {i}/{len(samples)}")


if __name__ == "__main__":
    main()
