"""Use isolated visual strokes even if the rest of a numeric token touches."""
from collections import Counter
from math import floor, ceil
import re

import numpy as np

from specialist_glyphs import CLASSES, DASH, features, separate
from specialist_style import propose
from specialist_quotes import review
from tatr_ocr.table_enhancer import overlaps, provisional


def components(gray, box, em):
    """Components in original coordinates. Reject broad horizontal/vertical rules."""
    import cv2
    x, y, r, b = box
    x, y = max(0, floor(x)), max(0, floor(y))
    patch = gray[y:ceil(b), x:ceil(r)]
    if patch.size < 4:
        return []
    _, _, data, _ = cv2.connectedComponentsWithStats(np.uint8(patch < 162), connectivity=8)
    result = []
    for i, j, w, h, area in data[1:].tolist():
        if (area < 2 or w > 2.3*em and h < .36*em or h > 1.75*em and w < .33*em):
            continue
        result.append([x+i, y+j, x+i+w, y+j+h])
    return sorted(result)


def locate(gray, box, text, em):
    marks = list(re.finditer(r"[-–−]", text))
    if not marks or not any(c.isdigit() for c in text) or not re.fullmatch(r"[\d\s.,()+±%<>=–−-]+", text):
        return []
    comps = components(gray, box, em)
    chars = [(y, b) for x, y, r, b in comps if b-y >= .58*em]
    if not chars:
        return []
    top, bottom = (int(np.median(column)) for column in zip(*chars))
    bars = []
    for x, y, r, b in comps:
        w, h = r-x, b-y
        if (.27*em <= w <= 1.55*em and h <= .32*em and w >= 1.75*h
                and y >= top+.19*em and b <= bottom-.1*em):
            bars.append((gray[y:b, x:r], y-top, bottom-b))
    if len(bars) != len(marks):
        return []
    return [(m.start(), patch) for m, patch in zip(marks, bars, strict=True)]


def revise(text, scores):
    chars = list(text)
    for j, row in scores:
        old = chars[j]
        new = CLASSES[int(row.argmax())]
        if new == old or new not in "-−–":
            continue
        before, after = text[:j].rstrip(), text[j+1:].lstrip()
        if not after or not after[0].isdigit():
            continue
        negative = not before or before[-1] in "(±=<>,"
        if (negative and new == "–") or (not negative and new == "−"):
            continue
        if row.max() >= (.74 if negative else .86) and row[CLASSES.index(old)] <= .19:
            chars[j] = new
    return "".join(chars)


def update(payload, image, cells, reader, style, quotes, peaks):
    tokens = payload["tokens"]
    ctx, owners, hits = provisional(tokens, cells)
    changes = payload["changes"]
    gray, em = np.asarray(image.convert("L")), payload["body"]
    patches, targets = [], []
    for i, t in enumerate(tokens):
        s = t["text"]
        if len(hits[i]) != 1 or len(s) > 80:
            continue
        for j, piece in locate(gray, t["bbox"], s, em):
            patches.append(features(piece, em, s, j))
            targets.append(("stroke", i, j))
        if s.isascii() and s.isdigit() and 2 <= len(s) <= 8:
            pieces = separate(gray, t["bbox"], s+"?", em)
            for j, piece in enumerate(pieces[1:-1], 1):
                h, w = piece[0].shape
                if max(w, h) > .48*em or piece[1] < .45*em:
                    continue
                for mark in (".", ","):
                    value = s[:j]+mark+s[j:]
                    if ctx.number_vote(owners[i], value):
                        patches.append(features(piece, em, value, j))
                        targets.append(("decimal", i, (mark, value)))
    for i, cell in enumerate(cells):
        if ctx.cells[i]["text"]:
            continue
        l, t, u, v = cell["bbox"]
        rectangles = components(gray, cell["bbox"], em)
        inside = []
        for x, y, r, b in rectangles:
            if (l < (x+r)/2 < u and .12 < ((y+b)/2-t)/(v-t) < .88
                    and x >= l-1 and r <= u+1):
                inside.append((x, y, r, b))
        if len(inside) != 1:
            continue
        x, y, r, b = inside[0]
        h, w = b-y, r-x
        if not (2 <= w <= min(1.8*em, .68*(u-l)) and h <= max(.30*em, 2) and w >= 1.9*h):
            continue
        rect = [x, y, r, b]
        if tokens and overlaps([{"bbox": rect}], tokens).max() >= .10:
            continue
        patches.append(features((gray[y:b, x:r], 0, 0), em, "?", 0))
        targets.append(("short_mark", i, rect))
    strokes, decimal = {}, {}
    for (kind, i, pos), row in zip(targets, reader.predict(patches), strict=True):
        if kind == "stroke":
            strokes.setdefault(i, []).append((pos, row))
        elif kind == "decimal":
            mark, value = pos
            if row[CLASSES.index(mark)] > .965:
                decimal.setdefault(i, set()).add(value)
        elif row[:len(DASH)].sum() > .88 and row.argmax() < len(DASH):
            mark = CLASSES[int(row.argmax())]
            changes.append(dict(index=len(tokens), before="", after=mark, reason=kind, cell=i))
            tokens.append(dict(text=mark, bbox=pos, confidence=float(row.max()), line_num=len(tokens),
                               span_num=0, block_num=0))
    for i, owner in enumerate(owners):
        if owner is None or len(hits[i]) != 1:
            continue
        value = tokens[i]["text"]
        suggested = propose(value, style)
        if "'" in value:
            box = tokens[i]["bbox"]
            suggested = review(value, suggested, box, peaks.get(tuple(box), []), gray, quotes)
        for reason, new in (("stroke", revise(value, strokes.get(i, []))),
                            ("decimal", next(iter(decimal[i])) if len(decimal.get(i, ())) == 1 else value),
                            ("typography", suggested)):
            if new != value:
                changes.append(dict(index=i, before=value, after=new, reason=reason))
                tokens[i] = dict(tokens[i], text=new)
                break
    payload["counts"] = dict(Counter(c["reason"] for c in changes))
    payload["classified"] += len(patches)
    return payload
