"""Assign OCR lines to cells using local geometry, never reference text."""
from collections import defaultdict
from math import ceil, floor, hypot
import re

import numpy as np

from third_party.tatr import postprocess as pp

# Coverage, center inclusion, normalized proximity and peer alignment.
DEFAULT_WEIGHTS = (.45, .10, .10, .35)


def overlaps(token, cells):
    """Keep all intersecting candidates, including ties, in TATR order."""
    x, y, xx, yy = token["bbox"]
    result = []
    for i, cell in enumerate(cells):
        a, b, c, d = cell["bbox"]
        if x < c and a < xx and y < d and b < yy:
            result.append((i, pp.iob(token["bbox"], cell["bbox"])))
    return result


def calculate_assignment_score(box, cell, coverage, alignment, weights):
    x, y, xx, yy = box
    left, top, right, bottom = cell["bbox"]
    cx, cy = (x + xx) / 2, (y + yy) / 2
    inside = left <= cx <= right and top <= cy <= bottom
    dx = (2 * cx - left - right) / (right - left)
    dy = (2 * cy - top - bottom) / (bottom - top)
    proximity = max(0, 1 - hypot(dx, dy))
    a, b, c, d = weights
    return a * coverage + b * inside + c * proximity + d * alignment


def _alignment(box, cell, row_peers, col_peers, vertical, horizontal):
    """Score only disputed axes. Anchor tokens do not depend on traversal order."""
    x, y, xx, yy = box
    scores = []
    if vertical:
        peers = (b for row in cell["row_nums"] for b in row_peers[row])
        delta = min((abs(y + yy - b[1] - b[3]) / (2 * (yy - y)) for b in peers), default=.5)
        scores.append(max(0, 1 - delta))
    if horizontal:
        peers = (b for col in cell["column_nums"] for b in col_peers[col])
        delta = min((min(abs(x - b[0]), abs(xx - b[2]), abs(x + xx - b[0] - b[2]) / 2)
                     / (yy - y) for b in peers), default=.5)
        scores.append(max(0, 1 - delta))
    return sum(scores) / len(scores) if scores else .5


def split_cross_column_tokens(token, left, right, image):
    """Split one line only at a supported image gap AND a unique word break."""
    if (image is None or left["row_nums"] != right["row_nums"]
            or max(left["column_nums"]) + 1 != min(right["column_nums"])):
        return None
    text = token["text"]
    breaks = list(re.finditer(r"\S\s+(?=\S)", text))
    if not breaks:
        return None
    x, y, xx, yy = token["bbox"]
    seam = (left["bbox"][2] + right["bbox"][0]) / 2
    if not x < seam < xx:
        return None
    start = max(0, floor(x))
    rect = start, max(0, floor(y)), min(image.width, ceil(xx)), min(image.height, ceil(yy))
    if rect[2] <= rect[0] or rect[3] <= rect[1]:
        return None
    ink = np.asarray(image.crop(rect).convert("L")) < 180
    ink = ink[ink.mean(axis=1) < .95]  # ignore horizontal table rules
    columns = np.flatnonzero(ink.any(axis=0)) + start
    before, after = columns[columns < seam], columns[columns >= seam]
    if not len(before) or not len(after):
        return None
    end_left, start_right = int(before[-1]) + 1, int(after[0])
    if start_right - end_left < max(3, .35 * (yy - y)):
        return None
    widths = end_left - before[0], after[-1] + 1 - start_right
    if min(widths) < .35 * (yy - y):
        return None
    ratio = widths[0] / sum(widths)
    cuts = []
    for match in breaks:
        a, b = text[:match.start() + 1].strip(), text[match.end():].strip()
        if abs(len(a) / (len(a) + len(b)) - ratio) <= .10:
            cuts.append((a, b))
    if len(cuts) != 1:
        return None
    a, b = cuts[0]
    return ({**token, "text": a, "bbox": [x, y, end_left, yy]},
            {**token, "text": b, "bbox": [start_right, y, xx, yy]})


def assign_tokens_to_cells(cells, tokens, candidates, image, weights):
    """Return one list per cell, retaining source indices on both halves of a split."""
    row_peers, col_peers = defaultdict(list), defaultdict(list)
    for token, choices in zip(tokens, candidates):
        strong = [i for i, value in choices if value >= .8]
        if len(strong) != 1:
            continue
        cell = cells[strong[0]]
        if len(cell["row_nums"]) == 1:
            row_peers[cell["row_nums"][0]].append(token["bbox"])
        if len(cell["column_nums"]) == 1:
            col_peers[cell["column_nums"][0]].append(token["bbox"])

    groups = [[] for _ in cells]
    scores = [0.] * len(tokens)
    for idx, (token, choices) in enumerate(zip(tokens, candidates)):
        if not choices:
            continue
        best, coverage = max(choices, key=lambda item: item[1])
        scores[idx] = coverage
        rivals = [i for i, value in choices if value >= .2]
        if len(rivals) == 2:
            l, r = sorted(rivals, key=lambda i: cells[i]["bbox"][0])
            parts = split_cross_column_tokens(token, cells[l], cells[r], image)
            if parts:
                ratios = [pp.iob(p["bbox"], cells[i]["bbox"]) for p, i in zip(parts, (l, r))]
                if min(ratios) >= .75:
                    groups[l].append((idx, parts[0]))
                    groups[r].append((idx, parts[1]))
                    scores[idx] = sum(ratios) / 2
                    continue
        # Keep outside captions and footnotes out. Only reconsider close calls.
        if coverage < .5:
            continue
        if len(rivals) >= 2 and coverage < .8:
            vertical = any(cells[i]["row_nums"] != cells[best]["row_nums"] for i in rivals)
            horizontal = any(cells[i]["column_nums"] != cells[best]["column_nums"] for i in rivals)
            ranked = []
            for i, value in choices:
                if value < .25:
                    continue
                alignment = _alignment(token["bbox"], cells[i], row_peers, col_peers, vertical, horizontal)
                score = calculate_assignment_score(token["bbox"], cells[i], value, alignment, weights)
                ranked.append((score, value, -i))
            _, scores[idx], negative_index = max(ranked)
            best = -negative_index
        groups[best].append((idx, token))
    return groups, scores
