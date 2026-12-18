"""Scoring only. Never supply reference cells to OCR or to table reconstruction."""
from collections import Counter
import unicodedata

import numpy as np

from .cell_metrics import nonempty
from .text_processing import ordered_lines


def compact(text):
    return "".join(text.split())


def symbols(text):
    return "".join(ch for ch in text if unicodedata.category(ch)[0] in "PS")


def group_by_reference(cells, tokens, threshold=.2):
    """Assign an OCR box at most once. Ignore captions outside the reference grid.

    Return raw strings in reading order. No spelling corrections, OCR-confidence
    filtering, punctuation conversion, splitting or imputation is performed.
    """
    boxes = np.asarray([t["bbox"] for t in tokens], dtype=float).reshape(-1, 4)
    grid = np.asarray([c["bbox"] for c in cells], dtype=float)
    wh = boxes[:, 2:] - boxes[:, :2]
    if not len(cells) or not np.isfinite(boxes).all() or (wh <= 0).any():
        raise ValueError("Invalid reference grid or OCR box")
    sizes = np.maximum(0, np.minimum(grid[:, None, 2:], boxes[:, 2:])
                       - np.maximum(grid[:, None, :2], boxes[:, :2]))
    cover = sizes.prod(axis=2) / wh.prod(axis=1)
    groups = [[] for _ in cells]
    for j, i in enumerate(cover.argmax(axis=0)):
        if cover[i, j] >= threshold:
            groups[i].append(tokens[j])
    return ["".join(compact(t["text"]) for line in ordered_lines(group) for t in line)
            for group in groups]


def raw_metrics(truth, tokens):
    """Preserve case, digits, multiplicity, Unicode symbols and reading order."""
    cells = sorted(truth, key=lambda c: (min(c["row_nums"]), min(c["column_nums"])))
    expected = [compact(c["cell_text"]) for c in cells]
    got = group_by_reference(cells, tokens)
    target = "".join(expected)
    # Legacy diagnostic deliberately counts all tokens, including captions.
    deficit = Counter(target) - Counter(compact("".join(t["text"] for t in tokens)))
    marks = [(symbols(x), symbols(y)) for x, y in zip(expected, got, strict=True)]
    missing = sum((Counter(x)-Counter(y)).total() for x, y in marks)
    extra = sum((Counter(y)-Counter(x)).total() for x, y in marks)
    return {
        "ocr_exact": int(got == expected),
        "ocr_stream_exact": int("".join(got) == target),
        "ocr_covered": int(not deficit),
        "char_deficit": deficit.total(),
        "symbol_deficit": sum(v for ch, v in deficit.items() if symbols(ch)),
        "symbol_exact": int(all(x == y for x, y in marks)),
        "symbol_missing": missing, "symbol_extra": extra,
        "symbol_count": sum(len(x) for x, _ in marks),
        "ocr_exact_cells": sum(bool(x) and x == y for x, y in zip(expected, got, strict=True)),
    }


def hit_counts(truth, predicted, baseline):
    """Paired exact hits on identical logical spans with all whitespace retained."""
    gold = nonempty(truth)
    current = gold & nonempty(predicted)
    before = gold & nonempty(baseline)
    return {"reference_cells": gold.total(), "matched_cells": current.total(),
            "fixed": (current-before).total(), "broken": (before-current).total()}
