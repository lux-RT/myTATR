"""Look for a faint decimal point in the source pixels of a numeric column."""
from collections import Counter
from functools import lru_cache
import re
from statistics import median

import numpy as np

from .cell_crop import crop_lines


def _has_point(pixels, count, split):
    """A narrow gap with ink at the baseline, between two digit bodies."""
    height, width = pixels.shape
    if height < 5 or width < count * 3:
        return False
    ink = (255. - pixels) / 255.
    # Estimate position with one half-width punctuation glyph. Only inspect
    # the middle of the gap, not the feet of the two adjacent digits.
    center = width * (split + .25) / (count + .5)
    radius = max(1., .15 * width / count)
    left, right = round(center - radius), round(center + radius)
    foot = max(2, round(height * .27))
    top = ink[:-foot].mean(axis=0)
    bottom = ink[-foot:].mean(axis=0)
    if (left < 1 or right >= width or top[:left].max() < .18 or top[right:].max() < .18):
        return False
    return any(top[x] < .18 and bottom[x] >= .13 and bottom[x] - top[x] > .09
               for x in range(left, right))


def point_candidates(image, cells):
    """Require aligned peer crops, consistent precision and visual evidence.

    Do not infer the value of a digit, shift a decimal or touch an existing
    separator. Limit this fallback to unsigned integers in non-header cells.
    """
    gray = np.asarray(image.convert("L"))

    @lru_cache(maxsize=None)
    def patch(index):
        lines = crop_lines(gray, cells[index]["bbox"])
        if len(lines) == 1:
            (x, y, right, bottom), _ = lines[0]
            return gray[y:bottom, x:right]
        return None

    columns = {}
    for i, cell in enumerate(cells):
        if (len(cell["column_nums"]) == len(cell["row_nums"]) == 1
                and not cell.get("column header") and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", cell["text"])):
            columns.setdefault(cell["column_nums"][0], {})[i] = cell["text"]
    result = {}
    for column in columns.values():
        precision = Counter(len(x.split(".")[1]) for x in column.values() if "." in x)
        if not precision or precision.most_common(1)[0][1] < 4:
            continue
        places, support = precision.most_common(1)[0]
        if support < .66 * (len(column)-1):
            continue
        for i, text in column.items():
            if not re.fullmatch(r"[1-9][0-9]{1,7}", text) or len(text) <= places:
                continue
            split = len(text) - places
            peers = [j for j, x in column.items() if len(x) == len(text)+1 and x.find(".") == split]
            if len(peers) < 3 or sum(len(x) == len(text) and x.isdigit()
                                     for x in column.values()) > len(peers) / 2:
                continue
            crop = patch(i)
            if crop is None or not _has_point(crop, len(text), split):
                continue
            boxes = [a.shape for j in peers if (a := patch(j)) is not None]
            if len(boxes) < 3:
                continue
            height, width = map(median, zip(*boxes))
            if (abs(crop.shape[0] - height) <= max(1, height*.15)
                    and abs(crop.shape[1] - width) <= max(1, height*.15)):
                result[i] = text[:split] + "." + text[split:]
    return result
