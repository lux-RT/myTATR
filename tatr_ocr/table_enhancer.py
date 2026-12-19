"""Table-level recognition from one image, detector output and predicted grid."""
from collections import Counter
from math import ceil, floor, isfinite
import re

import numpy as np
from PIL import Image

from .cell_crop import crop_lines
from .column_split import advance, _gutter
from .constrained_text import compact, decide, DASHES
from .context_consistency import TableContext, number_format
from .glyph_templates import components, Templates
from .text_processing import cell_text


def overlaps(tokens, cells):
    boxes = np.asarray([t["bbox"] for t in tokens], dtype=float).reshape(-1, 4)
    grid = np.asarray([c["bbox"] for c in cells], dtype=float).reshape(-1, 4)
    wh = boxes[:, 2:] - boxes[:, :2]
    if not np.isfinite(boxes).all() or (wh <= 0).any():
        raise ValueError("Invalid OCR geometry")
    common = np.maximum(0, np.minimum(boxes[:, None, 2:], grid[:, 2:]) -
                        np.maximum(boxes[:, None, :2], grid[:, :2]))
    return common.prod(axis=2) / wh.prod(axis=1)[:, None]


def provisional(tokens, cells):
    """Freeze the peer readings before making any changes."""
    owned = [[] for _ in cells]
    owners, candidates = [], []
    for token, weights in zip(tokens, overlaps(tokens, cells), strict=True):
        hits = np.flatnonzero(weights >= .2).tolist()
        candidates.append(hits)
        j = int(weights.argmax()) if hits else None
        owners.append(j)
        if j is not None:
            owned[j].append(token)
    ctx = TableContext([dict(c, text=cell_text(g, True)) for c, g in zip(cells, owned)])
    return ctx, owners, candidates


def cut_columns(gray, token, hits, ctx, glyphs):
    """Require two adjacent cells, a physical gap, and one unambiguous cut."""
    if len(hits) != 2 or token["confidence"] < .85:
        return
    li, ri = sorted(hits, key=lambda j: ctx.cells[j]["bbox"][0])
    left, right = ctx.cells[li], ctx.cells[ri]
    if (left["row_nums"] != right["row_nums"] or
            max(left["column_nums"])+1 != min(right["column_nums"])):
        return
    x, y, r, b = token["bbox"]
    if not all(c["bbox"][1] <= (y+b)/2 <= c["bbox"][3] for c in (left, right)):
        return
    gap = _gutter(gray, token["bbox"], (left["bbox"][2]+right["bbox"][0])/2)
    if not gap:
        return
    start, a, d, end = gap
    if d-a < max(3, .35*(b-y)):
        return
    ratio = (a-start)/(a-start+end-d)
    text = token["text"]
    choices = []
    for sep in re.finditer(r"\s+", text):
        prefix, suffix = text[:sep.start()], text[sep.end():]
        if not all(any(ch.isalnum() for ch in s) for s in (prefix, suffix)):
            continue
        share = advance(prefix)/(advance(prefix)+advance(suffix))
        if abs(share-ratio) <= .095:
            choices.append((prefix, suffix))
    if (not choices and d-a >= .55*(b-y) and len(text) == len(glyphs)
            and not number_format(text) and not re.search(r"\s", text)):
        # A fused string such as 2.134.65 needs two column format votes.
        k = sum(g.center < ((a+d)*.5-x)/(r-x) for g in glyphs)
        if 0 < k < len(text) and ctx.number_vote(li, text[:k]) and ctx.number_vote(ri, text[k:]):
            choices.append((text[:k], text[k:]))
    if len(choices) == 1:
        boxes = [[max(x, start), y, a, b], [d, y, min(end, r), b]]
        return [dict(token, text=t, bbox=box) for t, box in zip(choices[0], boxes)]


def _cover(mask, box, padding=1):
    x, y, r, b = box
    mask[max(0, floor(y)-padding):ceil(b)+padding, max(0, floor(x)-padding):ceil(r)+padding] = True


def _unread(gray, cells, mask):
    """Search both empty cells and uncovered lines in partly read cells."""
    remaining = gray.copy()
    remaining[mask] = 255
    for i, cell in enumerate(cells):
        for box, line in crop_lines(remaining, cell["bbox"]):
            x, y, r, b = box
            width, height = r-x, b-y
            if width < 2 or height < 1:
                continue
            # Edge fragments often belong to a detected neighbour, including rules.
            rim = mask[max(0, y-1):b+1, max(0, x-1):r+1]
            if rim.any() or int((gray[y:b, x:r] < 170).sum()) < 5:
                continue
            l, t, u, v = cell["bbox"]
            if not (l < (r+x)/2 < u and t < (b+y)/2 < v):
                continue
            if height <= 3:
                if not (4 <= width <= .72*(u-l) and width >= 2.5*height
                        and .23 <= ((y+b)/2-t)/(v-t) <= .77):
                    continue
            elif height < 5 or width < .12*height or width > 25*height:
                continue
            yield i, box, line


def _local_ok(ctx, i, text, score, low, box):
    x, y, r, b = box
    if not text:
        return False
    matching = any(compact(t["text"]) == compact(text) and t["bbox"][0] <= (x+r)/2 <= t["bbox"][2]
                   and t["bbox"][1] <= (y+b)/2 <= t["bbox"][3] for t in low)
    if b-y <= 3:
        return (len(text) == 1 and text in DASHES and score >= .84 and not ctx.cells[i]["text"]
                and (matching or ctx.repeated(i, text)))
    if not any(ch.isalnum() for ch in text):
        return score >= .95 and (matching or ctx.repeated(i, text))
    if matching and score >= .89:
        return True
    if len(compact(text)) == 1:
        return score >= .97 and (ctx.number_vote(i, text) or ctx.repeated(i, text))
    if len(compact(text)) < 3 and not number_format(text):
        return score >= .96 and (ctx.repeated(i, text) or ctx.format_vote(i, text))
    if (r-x) / (b-y) < .17*len(compact(text)):
        return False
    return score >= .96 or (score >= .9 and (ctx.format_vote(i, text) or ctx.number_vote(i, text)))


def fill(gray, cells, tokens, ctx, low, recognize, changes, review):
    mask = np.zeros(gray.shape, dtype=bool)
    for token in tokens:
        _cover(mask, token["bbox"])
    crops = list(_unread(gray, cells, mask))
    if not crops:
        return 0
    batches = []
    for _, _, line in crops:
        zoom = 2 if line.height < 48 else 1
        chip = line.resize((zoom*line.width, zoom*line.height), Image.Resampling.BICUBIC)
        batches.append(np.asarray(chip.convert("RGB")))
    for (i, box, _), (s, p) in zip(crops, recognize(batches), strict=True):
        if not isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Invalid local OCR score")
        x, y, r, b = box
        if mask[y:b, x:r].any():
            continue
        text = s.strip()
        note = dict(cell=i, bbox=box, after=text, confidence=float(p))
        if not _local_ok(ctx, i, text, p, low, box):
            review.append(dict(note, reason="unresolved_ink"))
            continue
        changes.append(dict(note, reason="recovered_line", before=""))
        tokens.append(dict(text=text, confidence=float(p), bbox=box, block_num=0,
                           line_num=len(tokens), span_num=0))
        _cover(mask, box)
    return len(crops)


def enhance(image, cells, raw, recognize):
    """One-way data flow. No reference data or final text is available here."""
    gray = np.asarray(image.convert("L"))
    original = raw["tokens"]
    ctx, owners, candidates = provisional(original, cells)
    glyphs = [components(gray, t["bbox"]) for t in original]
    bank = Templates()
    for i, (token, line) in enumerate(zip(original, raw["lines"], strict=True)):
        # The CTC decoder strips outer whitespace, RapidOCR returns it verbatim.
        # Compare the same representation only here, leaving the token intact.
        if token["text"].strip() != line["greedy"]:
            raise ValueError("Recognition evidence belongs to a different line")
        if owners[i] is not None and len(candidates[i]) == 1:
            bank.remember(i, token, line, glyphs[i])
    tokens, changes, review = [], [], []
    for i, (token, line) in enumerate(zip(original, raw["lines"])):
        details = dict(source=i, bbox=token["bbox"], before=token["text"], cell=owners[i])
        pieces = cut_columns(gray, token, candidates[i], ctx, glyphs[i])
        if pieces:
            changes.append(dict(details, after=[z["text"] for z in pieces], reason="column_cut"))
            tokens.extend(pieces)
            continue
        if owners[i] is None:
            tokens.append(token.copy())
            continue
        new, why, issue = decide(i, token, line, glyphs[i], ctx, owners[i], bank)
        if why:
            changes.append(dict(details, after=new, reason=why))
        if issue:
            review.append(dict(details, reason=issue))
        tokens.append(dict(token, text=new))
    for j, t in enumerate(tokens):
        t["line_num"] = j
    probes = fill(gray, cells, tokens, ctx, [d["token"] for d in raw["low"]],
                  recognize, changes, review)
    return {"tokens": tokens, "changes": changes, "review": review,
            "counts": dict(Counter(x["reason"] for x in changes)),
            "templates": bank.count(), "local_probes": probes}
