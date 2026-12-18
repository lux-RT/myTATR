"""Split wide OCR lines using a measured gutter and aligned crop readings."""
from math import ceil, floor
import re

import numpy as np

from .candidate_fusion import _spaces
from .cell_crop import _runs
from .context_consistency import number_format


def advance(text):
    return sum(.5 if c in ".,:;il| " else .7 if c in "()[]rt"
               else 1.35 if c in "±=×><≤≥w" else 1.5 if c in "WmM%" else 1. for c in text)


def same_line(a, b):
    height = min(a[3]-a[1], b[3]-b[1])
    return abs(a[1]+a[3]-b[1]-b[3]) <= height


def _gutter(gray, box, seam):
    """A blank band near the predicted edge, with real ink on both sides."""
    x, y, right, bottom = box
    height = bottom-y
    if min(seam-x, right-seam) < max(3, .3*height):
        return
    start = max(0, floor(x))
    pixels = gray[max(0, floor(y)):ceil(bottom), start:ceil(right)]
    if not pixels.size:
        return
    # A printed horizontal rule can occupy the top/bottom of the OCR line.
    ink = pixels < 165
    rim = max(1, round(.15*len(ink)))
    for band in (ink[:rim], ink[-rim:]):
        band[band.mean(axis=1) >= .8] = False
    occupied = ink.any(axis=0)
    cols = np.flatnonzero(occupied)
    if not len(cols):
        return
    gaps = []
    for lo, hi in _runs(~occupied):
        if hi-lo < max(2, .24*height) or min(lo-cols[0], cols[-1]+1-hi) < .19*height:
            continue
        distance = max(start+lo-seam, seam-start-hi, 0)
        if distance <= .3*height:
            gaps.append((distance, lo, hi))
    if not gaps:
        return
    _, lo, hi = min(gaps)
    return start+int(cols[0]), start+lo, start+hi, start+int(cols[-1])+1


def _reading(cell, box):
    """Use the matching line even if a long paragraph was rejected as a whole."""
    x, _, right, _ = box
    hits = [z for z in cell.get("second_pass", {}).get("lines", ())
            if z.get("bbox") and z["confidence"] >= .85 and same_line(z["bbox"], box)
            and min(right, z["bbox"][2])-max(x, z["bbox"][0]) >= .6*(right-x)]
    return hits[0] if len(hits) == 1 else None


def _compact(text):
    return "".join(text.split())


def _confirmed(part, reading):
    return reading and reading["confidence"] >= .90 and _compact(part) == _compact(reading["text"])


def _cuts(text, reads):
    # Matching the original non-space sequence is mandatory. In the absence
    # of a word break both independent reads must agree, including all digits.
    lengths = set()
    if reads[0]:
        lengths.add(len(_compact(reads[0]["text"])))
    if reads[1]:
        lengths.add(len(_compact(text))-len(_compact(reads[1]["text"])))
    count = 0
    for i, char in enumerate(text):
        if char.isspace():
            continue
        if count in lengths and count:
            pieces = (text[:i].rstrip(), text[i:])
            confirmed = [bool(_confirmed(t, z)) for t, z in zip(pieces, reads)]
            if all(confirmed) or (text[i-1].isspace() and any(confirmed)):
                yield pieces, confirmed
        count += 1


def _aligned_paragraphs(token, rows, boxes, ratio):
    """When both crops were skipped, require repeated starts and one clear word break."""
    height = token["bbox"][3]-token["bbox"][1]
    if token.get("confidence", 0) < .95 or boxes[1][0]-boxes[0][2] < .55*height:
        return
    for row, box in zip(rows, boxes):
        starts = [t["bbox"] for t in row if not same_line(t["bbox"], box)
                  and abs(t["bbox"][0]-box[0]) <= .35*height]
        if len(starts) < 2 or max(b[1] for b in starts)-min(b[1] for b in starts) < height:
            return
    text = token["text"]
    matches = []
    for sep in re.finditer(r"\s+", text):
        first, last = text[:sep.start()], text[sep.end():]
        if not all(sum(ch.isalpha() for ch in s) >= 3 for s in (first, last)):
            continue
        share = advance(first)/(advance(first)+advance(last))
        if abs(share-ratio) <= .065:
            matches.append((first, last))
    if len(matches) == 1:
        return [dict(text=t, bbox=b) for t, b in zip(matches[0], boxes)]


def _restore_spaces(text, local):
    # Preserve observed separators and never add a gap inside a number.
    compact = text.replace(" ", "")
    old, new = _spaces(text), _spaces(local)
    if (local.replace(" ", "") == compact and old < new and "  " not in local
            and not any(compact[p-1:p+1].isdigit() for p in new-old)):
        return local
    return text


def verified_pair(left, right, token, source_side, gray, context, target_index, rows):
    """Return two fragments in column order, without changing raw OCR data."""
    if len(left["column_nums"]) != 1 or len(right["column_nums"]) != 1:
        return
    x, y, end, bottom = token["bbox"]
    mid = (y+bottom)/2
    if not all(c["bbox"][1] <= mid <= c["bbox"][3] for c in (left, right)):
        return
    gap = _gutter(gray, token["bbox"], (left["bbox"][2]+right["bbox"][0])/2)
    if not gap:
        return
    first, a, b, last = gap
    ratio = (a-first)/(a-first+last-b)
    boxes = ([max(first, x), y, a, bottom], [b, y, min(last, end), bottom])
    if not left.get("second_pass") and not right.get("second_pass"):
        return _aligned_paragraphs(token, rows, boxes, ratio)
    reads = [_reading(c, box) for c, box in zip((left, right), boxes)]
    target = (right, left)[source_side]
    dst = 1-source_side
    proposals = []
    for parts, confirmed in _cuts(token["text"], reads):
        widths = [advance(p) for p in parts]
        if abs(widths[0]/sum(widths)-ratio) > (.22 if all(confirmed) else .12):
            continue
        part = parts[dst]
        if not all(any(ch.isalnum() for ch in p) for p in parts):
            continue
        if not confirmed[dst]:
            # A local crop can borrow the last digit of the preceding column.
            # Only trust the raw suffix with independent number-format support
            # or a matching reading differing by a multiplication sign.
            hit = reads[dst]
            if target["token_indices"] or not hit or token.get("confidence", 0) < .95:
                continue
            lookalike = (part != hit["text"] and part.replace("×", "x") == hit["text"].replace("×", "x"))
            numeric = (number_format(part) and hit["text"].endswith(part)
                       and context.number_vote(target_index, part))
            if not (lookalike or numeric):
                continue
        if not target["token_indices"] and target["text"] and target["text"] != part:
            # Do not overwrite an unrelated value. A malformed extra prefix
            # must be attributable to a fill, never to an assigned OCR token.
            crop = target.get("second_pass", {})
            if not (crop.get("reason") == "fill" and crop["local"] == target["text"]
                    and target["text"].endswith(part) and not number_format(target["text"])
                    and number_format(part) and context.number_vote(target_index, part)):
                continue
        pieces = []
        for text, box, read, exact in zip(parts, boxes, reads, confirmed):
            if exact:
                text = _restore_spaces(text, read["text"])
            pieces.append({"text": text, "bbox": box})
        proposals.append(pieces)
    if len(proposals) == 1:
        return proposals[0]
