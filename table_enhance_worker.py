"""First-stage table OCR and downstream rechecks in the pinned OCR environment."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from cell_ocr import recognizer
from character_ocr import CharacterReader
from enhance_cache import configure, identical_views, load
from enhance_stages import run_stage
from recheck_ocr import fallback, replace_local, review_orders, remaining_views
from run_benchmark import ROOT, read_json
from table_readout import check, settings
from tatr_ocr.candidate_fusion import combine
from tatr_ocr.cell_crop import recognize_cells
from tatr_ocr.character_fusion import refine
from tatr_ocr.character_marks import point_candidates
from tatr_ocr.layout_refinement import refine_layout
from tatr_ocr.multiscale import read_views, select_lines
from tatr_ocr.recheck_rules import apply_rules, evidence
from tatr_ocr.table_enhancer import enhance


def initialize(threads, *, final, folders):
    global CELL, CHAR, CACHE
    CELL = recognizer(threads)
    if final:
        CACHE = configure(folders, threads)
        CHAR = CharacterReader(ROOT/"models/ocr-v6/PP-OCRv6_rec_small.onnx", threads)


def first_pass(image, structure, raw):
    return enhance(image, structure["geometry"], raw, CELL)


def finish(image, assigned, enhanced):
    """Use the existing G recipe on this run's cells and tokens."""
    first = assigned["table"]
    saved = load(CACHE, assigned)
    local = saved["local"] if saved else recognize_cells(image, first, CELL)
    before = combine(first, local)
    original = identical_views(select_lines(image, before), saved["original"]) if saved else None
    cached_original = original is not None
    if original is None:
        original = read_views(image, before, CHAR)
    rescue, requested = fallback(image, first, local, CELL)
    candidates = replace_local(local, rescue)
    prior = combine(first, candidates) if rescue else before
    order, selected = review_orders(image, before, prior, original)
    skip = [r["index"] for r in original]
    added = identical_views(selected, saved.get("additional"), skip)
    cached_added = added is not None
    if added is None:
        added = remaining_views(selected, skip, CHAR)
    by_id = {r["index"]: r for r in original+added}
    rows = [dict(by_id[i], priority=p) for i, p in order["expanded"]]
    fixed = refine(prior, rows, point_candidates(image, prior["cells"]))
    layout = refine_layout(fixed, enhanced["tokens"], image)
    cells, changes = apply_rules(layout["cells"], evidence(candidates, rows),
                                 np.asarray(image.convert("L")), "BCDE")
    return dict(table=dict(layout, cells=cells), local_cells=len(candidates), rescue_requests=requested,
                rescues=len(rescue), reviewed_cells=len(rows), rules=changes,
                cache_hits=[bool(saved), cached_original, cached_added])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("enhanced", "final"), required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--crop-cache", type=Path, nargs=2)
    args = parser.parse_args()
    config = read_json(args.out/"readout-config.json")
    check(all(config[k] == v for k, v in settings(args.threads).items()), "Changed OCR environment")
    final = args.phase == "final"
    run_stage(args.out, args.phase, args.workers, args.threads, finish if final else first_pass,
              partial(initialize, final=final, folders=args.crop_cache))


if __name__ == "__main__":
    main()
