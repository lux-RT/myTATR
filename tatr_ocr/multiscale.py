"""Select from predicted text and local pixels only, with a bounded extra pass."""
import re

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .cell_crop import crop_lines
from .context_consistency import TableContext


VIEWS = ("detail", "contrast")


def _priority(index, cell, context):
    text = cell["text"].strip()
    prior = cell.get("second_pass", {})
    if not text:
        return 7
    score = cell["ocr_confidence"] or 0
    weight = 5 if prior.get("accepted") else 3 if prior else 0
    if score < .94:
        weight += 4
    elif score < .985:
        weight += 2
    if text.isdigit() and len(text) > 1 and not context.number_vote(index, text):
        weight += 3
    if re.search(r"[±=<>≥≤%\[\]{}°†′’ʼ]|[a-z][A-Z]|\d[A-Za-z(]|[a-zA-Z]{10}", text):
        weight += 3
    if re.search(r"[A-Za-z]", text):
        weight += 1
    if cell.get("column header"):
        weight += 2
    return weight


def select_lines(image, table, budget=16):
    """Score every cell, including high-confidence cells. Skip blank image crops."""
    if budget <= 0:
        raise ValueError("Expected a positive cell budget")
    gray = np.asarray(image.convert("L"))
    ctx = TableContext(table["cells"])
    ranked = [(_priority(i, c, ctx), i) for i, c in enumerate(table["cells"])]
    selected = []
    for priority, index in sorted(ranked, key=lambda z: (-z[0], z[1])):
        if priority <= 0 or len(selected) >= budget:
            break
        lines = crop_lines(gray, table["cells"][index]["bbox"])
        if lines:
            selected.append((index, priority, lines))
    return selected


def enhanced(line, view):
    # Change context and effective glyph scale as well as interpolation.
    # Simply zooming a patch would be undone by the 48-pixel normalization.
    if view == "detail":
        wide = line.resize((round(line.width*3.6), line.height*3), Image.Resampling.LANCZOS)
        return wide.filter(ImageFilter.UnsharpMask(radius=1.2, percent=90, threshold=4))
    if view == "contrast":
        patch = ImageOps.autocontrast(line, cutoff=1)
        patch = patch.resize((line.width*4, line.height*4), Image.Resampling.BICUBIC)
        patch = patch.point(lambda x: 1.25*x-32)
        return ImageOps.expand(patch, border=max(1, round(patch.height*.09)), fill=255)
    raise ValueError("Unknown view")


def read_views(image, table, reader, budget=16):
    results, tasks = [], []
    for index, priority, lines in select_lines(image, table, budget):
        rows = []
        for box, line in lines:
            record = {"bbox": box}
            for view in VIEWS:
                tasks.append((record, view, enhanced(line, view)))
            rows.append(record)
        results.append({"index": index, "priority": priority, "lines": rows})
    if tasks:
        predictions = reader([t[2] for t in tasks])
        for (record, view, _), prediction in zip(tasks, predictions, strict=True):
            record[view] = prediction
    return results
