"""Optional interventions on a frozen table. No references or PDF text are inputs."""
from collections import Counter
from difflib import SequenceMatcher
import re

import numpy as np

from .cell_crop import crop_lines
from .character_fusion import _paths
from .context_consistency import TableContext, pattern
from .multiscale import VIEWS


NUM = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
INTERVAL = re.compile(rf"\s*{NUM}\s*-\s*{NUM}\s*")
SIGNED = re.compile(rf"-{NUM}%?")
NUMBER = re.compile(r"([+\-−]?)([0-9]{1,8})(?:([.,])([0-9]{1,6}))?(%?)")


def evidence(local, rows):
    """Keep the local read separate from the two weighted character beams."""
    result = {}
    for sample in local:
        text = " ".join(line["text"] for line in sample["lines"]).strip()
        score = min(line["confidence"] for line in sample["lines"])
        result[sample["index"]] = (text, score, ())
    for row in rows:
        i = row["index"]
        text, score, _ = result.get(i, ("", 0., ()))
        beams = tuple(_paths(row["lines"], view, False) for view in VIEWS)
        result[i] = (text, score, beams)
    return result


def _support(new, obs):
    local, score, beams = obs
    return int(new == local and score >= .85) + sum(b.get(new, 0.) >= .28 for b in beams)


def math_edit(i, old, ctx, obs):
    # Intervals and signed numbers have different conventions. Never replace all '-'.
    if INTERVAL.fullmatch(old):
        return old.replace("-", "–"), "range"
    if SIGNED.fullmatch(old):
        new = "−" + old[1:]
        if ctx.format_vote(i, new) and _support(new, obs):
            return new, "minus"
    variants = [(">=", "≥"), ("<=", "≤"), ("+/-", "±"), ("x", "×")]
    for mark, symbol in variants:
        if mark not in old or not any(c.isdigit() for c in old):
            continue
        new = old.replace(mark, symbol)
        if mark == "x" and not re.fullmatch(rf"{NUM}\s*x\s*{NUM}", old):
            continue
        if ctx.format_vote(i, new) and _support(new, obs) >= 2:
            return new, "operator"
    return None


def dot_ink(patch, count, split):
    """Test for a separate dark foot near the position of a digit separator."""
    h, w = patch.shape
    if h < 5 or w < count * 2 or not 0 < split < count:
        return False
    darkness = (255. - patch.astype(float)) / 255.
    step = w / (count + .5)
    center = (split + .25) * step
    lo, hi = max(1, round(center - .30*step)), min(w-1, round(center + .30*step)+1)
    foot = max(2, round(.30*h))
    top = darkness[:-foot].mean(axis=0)
    bottom = darkness[-foot:].max(axis=0)
    if lo >= hi or not (top[:lo].max() > .22 and top[hi:].max() > .22):
        return False
    return any(top[k] < .14 and bottom[k] >= .30 and bottom[k] - top[k] > .21
               for k in range(lo, hi))


def tiny_edit(i, old, ctx, obs, gray):
    """Test new separators and small trailing marks with image and read support."""
    local, score, beams = obs
    options = Counter()
    if local and score >= .8:
        options[local] += 1
    for beam in beams:
        options.update({s: 1 for s, v in beam.items() if v >= .18})
    options.pop(old, None)
    if not options:
        return None
    number = NUMBER.fullmatch(old)
    cell = ctx.cells[i]
    probes = []
    for new, votes in options.most_common():
        other = NUMBER.fullmatch(new)
        if number and other and other[3]:
            if (number[1] != other[1] or number[5] != other[5]
                    or number[2]+(number[4] or "") != other[2]+other[4]
                    or (number[3] and len(number[2]) != len(other[2]))):
                continue
            if not ctx.number_vote(i, new) or (len(other[4]) == 3 and votes < 2):
                continue
            probes.append((new, other))
        elif (votes >= 2 and old and new[:-1] == old and new[-1:] in (".", ",", "*", "†", "‡")
              and old[-1].isalnum() and not (number and new[-1] in ".,")):
            probes.append((new, None))
    if not probes:
        return None
    crops = crop_lines(gray, cell["bbox"])
    if len(crops) != 1:
        return None
    (x, y, r, b), _ = crops[0]
    pixels = gray[y:b, x:r]
    for new, other in probes:
        if other:
            sign = int(bool(other[1]))
            count = len(other[2]+other[4])+sign+int(bool(other[5]))
            if dot_ink(pixels, count, len(other[2])+sign):
                return new, "separator_ink"
        else:
            h, w = pixels.shape
            sep = np.flatnonzero((pixels < 180).sum(axis=0) == 0)
            if not len(sep) or not 1 <= w-sep[-1]-1 <= max(2, .6*h):
                continue
            mark = pixels[:, sep[-1]+1:] < 180
            yy = np.nonzero(mark)[0]
            if len(yy) and ((new[-1] in ".," and yy.min() >= .55*h)
                            or (new[-1] not in ".," and yy.max() <= .65*h)):
                return new, "trailing_ink"
    return None


def ranked_edit(i, old, ctx, obs):
    """Rank existing candidates only. Require multiple agreeing reads and a margin."""
    local, confidence, beams = obs
    if len(beams) != 2 or not all(beams) or not old:
        return None
    prior = ctx.cells[i]["ocr_confidence"] or 0.
    scores = Counter({old: .65 + .7*prior})
    if local:
        scores[local] += confidence
    for beam in beams:
        scores.update(beam)
    for text in list(scores):
        if not text or text == old:
            continue
        if ctx.repeated(i, text):
            scores[text] += .60
        if pattern(text) != pattern(old) and ctx.format_vote(i, text):
            scores[text] += .35
    winner, best = scores.most_common(1)[0]
    if (not winner or winner == old or best < scores[old] + .38 or _support(winner, obs) < 2
            or re.findall(r"\d", winner) != re.findall(r"\d", old)
            or re.findall(r"[+\-−±%<>≤≥]", winner) != re.findall(r"[+\-−±%<>≤≥]", old)):
        return None
    # Neither delete a numeric separator nor split a sequence of digits.
    if (any(c.isdigit() for c in old)
            and (re.findall(r"[.,]", old) != re.findall(r"[.,]", winner)
                 or re.search(r"\d\s+\d", winner))):
        return None
    if "".join(winner.split()) == "".join(old.split()):
        if len(winner.split()) > len(old.split()) and not re.search(r"\s[./-]|[./-]\s", winner):
            return winner, "rank_spaces"
        return None
    if (len(old) < 3 or len(winner) < len(old) or abs(len(winner) - len(old)) > 2
            or SequenceMatcher(None, old, winner, autojunk=False).ratio() < .70):
        return None
    if _support(winner, obs) == 3 or ctx.repeated(i, winner) or ctx.format_vote(i, winner):
        return winner, "rank_consensus"
    return None


def apply_rules(cells, observed, gray, recipe):
    """Each pass reads a single snapshot. Never edit a split token fragment."""
    current = cells
    reasons = Counter()
    for stage in "FED":
        if stage not in recipe:
            continue
        ctx = TableContext(current)
        updated = list(current)
        for i, cell in enumerate(current):
            if cell.get("token_fragments"):
                continue
            text = cell["text"]
            obs = observed.get(i, ("", 0., ()))
            if stage == "F":
                action = ranked_edit(i, text, ctx, obs)
            elif stage == "E":
                action = tiny_edit(i, text, ctx, obs, gray)
            else:
                action = math_edit(i, text, ctx, obs)
            if action:
                new, reason = action
                updated[i] = dict(cell, text=new, ocr_confidence=None)
                reasons[reason] += 1
        current = updated
    return current, dict(reasons)
