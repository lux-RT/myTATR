"""Extract text lines inside a predicted cell. No labels or PDF words are inputs."""
from math import ceil, floor, isfinite

import numpy as np
from PIL import Image, ImageOps


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def crop_lines(gray, box):
    """Return (source rectangle, padded grayscale line) pairs in reading order.

    Coordinates refer to the original image, before adding the synthetic margin.
    Reject busy/multicolumn or implausibly wide lines instead of truncating them.
    """
    if len(box) != 4 or not all(isfinite(x) for x in box):
        raise ValueError("Invalid cell rectangle")
    x, y, right, bottom = box
    height, width = gray.shape
    x0, y0 = max(0, floor(x)), max(0, floor(y))
    x1, y1 = min(width, ceil(right)), min(height, ceil(bottom))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    pixels = gray[y0:y1, x0:x1].copy()
    ink = pixels < 170
    h, w = ink.shape
    # Remove rules touching the rim only. Keep short centred minus/dash marks.
    rows = np.arange(h)
    cols = np.arange(w)
    rule_y = (ink.mean(axis=1) > .88) & ((rows < .18*h) | (rows >= .82*h))
    rule_x = (ink.mean(axis=0) > .90) & ((cols < .12*w) | (cols >= .88*w))
    pixels[rule_y, :] = 255
    pixels[:, rule_x] = 255
    ink = pixels < 170
    bands = []
    for a, b in _runs(ink.any(axis=1)):
        if bands and a - bands[-1][1] <= 1:
            bands[-1][1] = b
        else:
            bands.append([a, b])
    if len(bands) > 12:
        return []
    lines = []
    for a, b in bands:
        if b-a <= 2 and (a == 0 or b == h) and h > 5:
            continue
        occupied = np.flatnonzero(ink[a:b].any(axis=0))
        l, r = int(occupied[0]), int(occupied[-1])+1
        if int(ink[a:b].sum()) < 3:
            continue
        line_h = max(6, b-a)
        if (r-l) > 32*line_h:
            return []
        # Tight ink bounds plus white margin avoid borrowing neighbouring text.
        margin = max(1, round(line_h * .18))
        pad_y = margin + max(0, (line_h-(b-a))//2)
        line = Image.fromarray(pixels[a:b, l:r])
        line = ImageOps.expand(line, border=(margin, pad_y), fill=255)
        rect = [x0+l, y0+a, x0+r, y0+b]
        lines.append((rect, line))
    return lines


def recognize_cells(image, table, recognize):
    """The recognizer receives only locally enlarged crops, never old text."""
    gray = np.asarray(image.convert("L"))
    batches, groups = [], []
    for index, cell in enumerate(table["cells"]):
        lines = crop_lines(gray, cell["bbox"])
        if not lines:
            continue
        groups.append((index, [rect for rect, _ in lines]))
        for _, line in lines:
            # The PP-OCR recognition head also normalizes to a 48-pixel height.
            zoom = 2 if line.height < 48 else 1
            enlarged = line.resize((line.width * zoom, line.height * zoom), Image.Resampling.BICUBIC)
            batches.append(np.asarray(enlarged.convert("RGB")))
    if not batches:
        return []
    words = iter(recognize(batches))
    candidates = []
    for index, boxes in groups:
        lines = []
        for rect in boxes:
            text, score = next(words)
            if not isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid recognition score")
            lines.append({"bbox": rect, "text": text.strip(), "confidence": float(score)})
        candidates.append({"index": index, "lines": lines})
    if next(words, None) is not None:
        raise ValueError("More OCR results than crops")
    return candidates
