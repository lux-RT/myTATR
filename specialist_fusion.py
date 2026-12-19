"""Resolve two independent image readings and a learned glyph classifier."""
from collections import Counter
from difflib import SequenceMatcher
import re

import numpy as np

from specialist_glyphs import CLASSES, DASH, body_size, separate, features
from specialist_terms import TERM
from tatr_ocr.cell_crop import crop_lines
from tatr_ocr.context_consistency import number_format
from tatr_ocr.constrained_text import compact, isolated_change
from tatr_ocr.table_enhancer import provisional, overlaps

GROUPS = (DASH, "1Il", "0Oo", "5S", "B8", ".,", "×x", "a°")
MINUS = re.compile(r"^[-–−]\d+(?:[.,]\d+)?%?$")


def match_boxes(first, second):
    """Mutual best correspondence, with a coverage check in both directions."""
    if not first or not second:
        return {}, set(range(len(second)))
    a = overlaps(first, second)
    b = overlaps(second, first)
    similarity = np.minimum(a, b.T)
    pairs = {}
    for i, j in enumerate(similarity.argmax(1)):
        if similarity[i, j] >= .62 and i == similarity[:, j].argmax():
            pairs[i] = int(j)
    return pairs, set(np.flatnonzero((b.max(axis=1) < .13) & (a.max(axis=0) < .13)).tolist())


def correspond(text, value):
    """Change individual glyphs while retaining old gaps on same-length strings."""
    if len(compact(text)) != len(compact(value)):
        raise ValueError("Cannot transfer gaps to a string of different length")
    chars = iter(compact(value))
    return "".join(c if c.isspace() else next(chars) for c in text)


def prob(row, c):
    return float(row[CLASSES.index(c)]) if c in CLASSES else 0.


def group(a, b):
    return any(a in s and b in s for s in GROUPS)


def _numeric_vote(ctx, owner, text):
    return owner is not None and ctx.number_vote(owner, text)


def _direct(text, glyphs, ctx, owner, rival):
    """Use visual corrections only for plausible confusions. Never change one digit to another."""
    chars = list(compact(text))
    if not glyphs or len(chars) != len(glyphs):
        return text, []
    edits = []
    for j, (old, scores) in enumerate(zip(chars, glyphs)):
        if old not in DASH+"I1lO0oS5B8.,x×a°":
            continue
        new = CLASSES[int(scores.argmax())]
        if new == old or not group(old, new):
            continue
        confidence = prob(scores, new)
        candidate = "".join(chars[:j])+new+"".join(chars[j+1:])
        agrees = compact(rival) == candidate
        if old in DASH:
            if new == "−" and not (j+1 < len(chars) and chars[j+1].isdigit()
                                   and (not j or chars[j-1] in "(=±[,<")):
                continue
            if new == "—" and len(chars) > 1:
                continue
            if MINUS.fullmatch(candidate) and new == "–":
                continue
            threshold = .73 if new == "−" else .86
            if new == "–" and j and j+1 < len(chars) and chars[j-1].isalpha() and chars[j+1].isalpha():
                threshold = .98
        elif old in ".,":
            threshold = .965 if agrees or _numeric_vote(ctx, owner, candidate) else .995
            if old == "." and new == "," and re.search(r"\d\.\d", text) and not (
                    agrees or _numeric_vote(ctx, owner, candidate)):
                continue
        elif new.isdigit():
            if not (agrees or _numeric_vote(ctx, owner, candidate)):
                continue
            threshold = .96
        elif old.isdigit():
            if not agrees or number_format(text):
                continue
            threshold = .985
        elif old in "x×" and new == "×":
            if not any(k.isdigit() for k in chars):
                continue
            threshold = .975
        else:
            threshold = .91 if agrees else .999
        if confidence >= threshold and prob(scores, old) <= .18:
            chars[j] = new
            edits.append([j, old, new, round(confidence, 4)])
    return correspond(text, "".join(chars)), edits


def _word_vote(old, new, terms):
    """A lexicon may select between two readings, never invent a new string."""
    if TERM.sub("#", old) != TERM.sub("#", new) or not terms:
        return False
    a, b = TERM.findall(old), TERM.findall(new)
    if len(a) != len(b):
        return False
    changes = [(x, y) for x, y in zip(a, b) if x != y]
    if len(changes) != 1:
        return False
    u, v = changes[0]
    return (len(u) >= 2 and len(v) >= len(u) and not terms.get(u) and terms.get(v, 0) >= 35
            and (len(u) == len(v) or len(u) >= 5) and isolated_change(u, v) is not None)


def _choose(token, second, observed, alternate, ctx, owner, terms):
    """Keep high-risk numerical substitutions conditional on aligned pixels."""
    text = token["text"]
    rival = second["text"] if second else ""
    direct, edits = _direct(text, observed, ctx, owner, rival)
    if edits:
        return direct, "trained_glyph", edits
    if not second or not rival or compact(text) == compact(rival):
        return text, None, []
    a, b = compact(text), compact(rival)
    confidence, prior = second["confidence"], token["confidence"]
    if confidence >= .90 and _word_vote(text, rival, terms):
        return rival, "printed_word", []
    edit = isolated_change(a, b)
    if edit is not None:
        j, old, new = edit
        if old in DASH and old and new in DASH:
            return text, None, []
        if old and old.isdigit() and new.isdigit():
            return text, None, []
        if alternate:
            score = prob(alternate[j], new)
            if (confidence >= .85 and score >= (.965 if new.isdigit() or old.isdigit() else .88)
                    and prob(alternate[j], old) < .08 and
                    (not old or group(old, new) or (not old.isdigit() and not new.isdigit()))):
                if not old and new in ".,−-–" and not _numeric_vote(ctx, owner, rival) and score < .97:
                    return text, None, []
                return (correspond(text, rival) if old else rival), "medium_glyph", [[j, old, new, round(score, 4)]]
    if re.findall(r"\d", a) != re.findall(r"\d", b):
        return text, None, []
    if re.findall(r"[.,+\-–—−±%*†‡]", a) != re.findall(r"[.,+\-–—−±%*†‡]", b):
        return text, None, []
    if len(b) < len(a) or len(b) > len(a)+2:
        return text, None, []
    repeated = owner is not None and ctx.repeated(owner, rival)
    if ((repeated and confidence >= .93) or
            (confidence >= .975 and confidence-prior > .11 and len(a) >= 3 and
             SequenceMatcher(None, a, b, autojunk=False).ratio() >= .64)):
        return rival, "medium_agreement" if repeated else "medium_confidence", []
    return text, None, []


def _empty_marks(gray, cells, ctx, em, reader):
    items, patches = [], []
    for i, c in enumerate(cells):
        if ctx.cells[i]["text"]:
            continue
        lines = crop_lines(gray, c["bbox"])
        if len(lines) != 1:
            continue
        (x, y, r, b), _ = lines[0]
        l, t, u, v = c["bbox"]
        w, h = r-x, b-y
        if (not .19 <= ((y+b)/2-t)/(v-t) <= .81 or w > .77*(u-l) or
                not 2 <= w <= max(5, 2.*em) or h > 1.22*em or l >= x or r >= u):
            continue
        segment = gray[y:b, x:r]
        if np.count_nonzero(segment < 165) < 2:
            continue
        items.append((i, [x, y, r, b]))
        patches.append(features((segment, 0, 0), em, "?", 0))
    for (i, rect), p in zip(items, reader.predict(patches), strict=True):
        x, y, r, b = rect
        w, h = r-x, b-y
        s = CLASSES[int(p.argmax())]
        mass = float(p[:len(DASH)].sum())
        if (w >= 1.65*h and h <= max(2, .34*em) and mass >= .76 and
                (.17*em <= w <= 1.85*em) and s in DASH):
            yield i, rect, s, prob(p, s)
        elif s in "+*±" and prob(p, s) >= .965 and .5*h <= w <= 1.7*h:
            yield i, rect, s, prob(p, s)


def resolve(image, cells, small, medium, reader, terms=None):
    first, second = small["tokens"], medium["tokens"]
    gray = np.asarray(image.convert("L"))
    em = body_size(gray)
    pairs, extras = match_boxes(first, second)
    ctx, owners, hits = provisional(first, cells)
    patches, locations = [], {}
    for i, t in enumerate(first):
        if owners[i] is None or len(hits[i]) != 1:
            continue
        values = [t["text"]]
        if i in pairs:
            values.append(second[pairs[i]]["text"])
        for variant, text in enumerate(values):
            seq = compact(text)
            if variant and len(seq) == len(compact(values[0])):
                locations[i, variant] = locations.get((i, 0), (0, 0))
                continue
            pieces = separate(gray, t["bbox"], seq, em)
            start = len(patches)
            for j, part in enumerate(pieces):
                patches.append(features(part, em, seq, j))
            locations[i, variant] = (start, len(patches))
    predicted = reader.predict(patches)

    def get(i, version):
        a, b = locations.get((i, version), (0, 0))
        return list(predicted[a:b])

    result, changes = [], []
    for i, t in enumerate(first):
        other = second[pairs[i]] if i in pairs else None
        text, reason, edits = _choose(t, other, get(i, 0), get(i, 1), ctx, owners[i], terms)
        if reason:
            changes.append(dict(index=i, before=t["text"], after=text, reason=reason, evidence=edits))
        result.append(dict(t, text=text))
    for j in sorted(extras):
        token = second[j]
        if token["confidence"] < .965 or not any(c.isalnum() for c in token["text"]):
            continue
        cover = overlaps([token], cells)[0]
        if len(cover) and cover.max() >= .77:
            i = int(cover.argmax())
            if ctx.cells[i]["text"] or (len(token["text"]) < 2 and not _numeric_vote(ctx, i, token["text"])):
                continue
            changes.append(dict(index=len(result), before="", after=token["text"], reason="medium_fill"))
            result.append(dict(token, line_num=len(result)))
    ctx, _, _ = provisional(result, cells)
    for i, box, text, score in _empty_marks(gray, cells, ctx, em, reader):
        t = dict(text=text, bbox=box, confidence=score, line_num=len(result), block_num=0, span_num=0)
        if result and overlaps([t], result).max() >= .15:
            continue
        changes.append(dict(index=len(result), before="", after=text, reason="isolated_mark", cell=i))
        result.append(t)
    return dict(tokens=result, changes=changes, counts=dict(Counter(c["reason"] for c in changes)),
                matches=len(pairs), classified=len(patches), body=em)
