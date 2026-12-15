"""Conservative fusion of two character lattices with the previous cell OCR."""
from collections import Counter
from copy import deepcopy
from math import isfinite
import re

from .candidate_fusion import _spaces, _spacing_candidate
from .context_consistency import TableContext
from .multiscale import VIEWS


def _paths(lines, view, greedy):
    """Combine line alternatives without letting a missing line erase a word."""
    beam = {"": 1.}
    for line in lines:
        data = line[view]
        choices = [(data["greedy"], 1.)] if greedy else data["paths"]
        if (not choices or not 0 <= data["confidence"] <= 1
                or any(not isinstance(s, str) or not isfinite(p) or not 0 < p <= 1 for s, p in choices)
                or abs(sum(p for _, p in choices) - 1) > .001):
            raise ValueError("Invalid OCR path weights")
        merged = Counter()
        for prefix, mass in beam.items():
            for suffix, weight in choices:
                if suffix:
                    merged[(prefix + " " + suffix).strip()] += mass * weight
        beam = dict(merged.most_common(12))
    return beam


def _unsafe_prior(previous, current):
    """Check earlier accepted edits even when the crop is outside the budget."""
    old = previous["original"]
    if not old:
        # A short sequence of isolated strokes is often border noise.
        return bool(re.fullmatch(r"[A-Za-z|] [A-Za-z|]", current))
    if old.replace(" ", "") == current.replace(" ", ""):
        compact = current.replace(" ", "")
        return any(re.search(r"[-_/]", compact[p-1:p+1]) for p in _spaces(current) - _spaces(old))
    marks = r"[\d+\-−±<>=≤≥%†‡*]"
    if re.findall(marks, old) != re.findall(marks, current) or old.casefold() == current.casefold():
        return True
    # Preserve variable names, letter footnotes and units accompanying numbers.
    suffix = r"(?<=\d)(?:[^\W\d_]+|[°′″]+)"
    return re.findall(suffix, old) != re.findall(suffix, current)


def _balanced(text):
    stack = []
    closing = {")": "(", "]": "[", "}": "{"}
    for ch in text:
        if ch in "([{":
            stack.append(ch)
        elif ch in closing and (not stack or stack.pop() != closing[ch]):
            return False
    return not stack


def _mark_edit(old, beams):
    """Pool evidence for a single aligned glyph, ignoring unrelated OCR errors."""
    balanced = _balanced(old)
    for pos, ch in enumerate(old):
        choices = ""
        if ch in "()[]{}" and not balanced:
            choices = "([{" if ch in "([{" else ")]}"
        elif ch == "-" and pos and old[pos-1].isdigit() and old[pos+1:pos+2].isdigit():
            choices = "–"
        elif ch == "'" and pos and old[pos-1].isalpha() and old[pos+1:pos+2].isalpha():
            choices = "’"
        for alt in choices:
            new = old[:pos] + alt + old[pos+1:]
            if new == old or not _balanced(new):
                continue
            votes = []
            for beam in beams:
                votes.append(sum(m for s, m in beam.items() if len(s) == len(old) and s[pos] == alt
                                 and sum(a != b for a, b in zip(s, new)) <= 1))
            if min(votes) >= .1 and max(votes) >= .45:
                return new, "bracket" if ch in "()[]{}" else "typography", votes
            # If a final closer is mismatched, the opening glyph constrains
            # its type. Require a second pair in this cell and visual support
            # for a closer at this position, even when the beam splits types.
            if (pos == len(old)-1 and ch in ")]}" and alt in old[:-1]
                    and all(b.get(old, 0.) < .12 for b in beams)
                    and any(sum(m for s, m in b.items() if s[:-1] == old[:-1]
                                and s[-1] in ")]}") >= .25 for b in beams)):
                return new, "paired_closer", votes
    return None


def _spacing(index, old, beams, ctx):
    compact = old.replace(" ", "")
    observed = _spaces(old)
    votes = Counter()
    for beam in beams:
        for text, mass in beam.items():
            if text.replace(" ", "") != compact or "  " in text or not observed < _spaces(text):
                continue
            additions = _spaces(text) - observed
            if any(compact[p-1:p+1].isdigit() or re.search(r"[-_/.†‡*°]", compact[p-1:p+1])
                   for p in additions):
                continue
            proposed = _spacing_candidate(old, text)
            votes[proposed] += mass
    for new, total in votes.most_common():
        # The original thresholds use a sum over two views. Preserve the
        # per-view evidence threshold in the single, unenhanced control.
        total *= 2 / len(beams)
        # Include partial one-sided gaps in the support for a binary operator.
        support = [sum(m for s, m in b.items() if _spacing_candidate(old, s) == new) for b in beams]
        contextual = ctx.format_vote(index, new)
        if re.search(r"\d\s*±\s*\d", old):
            # Spacing of numeric pairs varies considerably from paper to paper.
            if contextual and total >= .12:
                return new, "spacing", support
        elif (min(support) >= .05 and total >= .47) or (contextual and total >= .15):
            return new, "spacing", support
    return None


def _operator_style(cells, candidates, greedy, views):
    """Find repeated numeric pairs with consistent spacing in this table.

    Require both existing spaced pairs and supporting crops. Never infer a
    symbol or a number from another cell, only the spaces around the operator.
    """
    groups = {}
    for i, cell in enumerate(cells):
        match = re.fullmatch(r"(\d+(?:\.\d+)?) *(±|×|=) *(\d+(?:\.\d+)?)", cell["text"])
        if match:
            groups.setdefault(match[2], {})[i] = " ".join(match.groups())
    result = {}
    for group in groups.values():
        already = sum(cells[i]["text"] == spaced for i, spaced in group.items())
        if already < 3 or already < len(group)/3:
            continue
        confirmed = 0
        for i, spaced in group.items():
            if i not in candidates:
                continue
            support = [_paths(candidates[i], v, greedy).get(spaced, 0.) for v in views]
            if sum(support) / len(views) >= .25:
                confirmed += 1
        if confirmed >= 3:
            result.update((i, s) for i, s in group.items() if cells[i]["text"] != s)
    return result


def _select(index, cell, lines, ctx, greedy, views):
    old = cell["text"]
    prior = cell.get("second_pass", {})
    beams = [_paths(lines, v, greedy) for v in views]
    if not all(beams):
        return None
    score = min(line[v]["confidence"] for v in views for line in lines)
    if old and score >= .75:
        edit = _mark_edit(old, beams) or _spacing(index, old, beams, ctx)
        if edit:
            return edit
    # Exact agreement across views is necessary, never sufficient on its own.
    best = [next(iter(b)) for b in beams]
    if len(set(best)) != 1 or best[0] == old or score < .88:
        return None
    new = best[0]
    weights = [b[new] for b in beams]
    if min(weights) < .45 or prior.get("local") != new:
        return None
    if not old:
        if (new.isdigit() and score >= .97 and prior.get("local_confidence", 0) >= .97
                and all(line["bbox"][2] - line["bbox"][0] >= 3 for line in lines)):
            return new, "digit_fill", weights
        return None
    if re.findall(r"\d", old) != re.findall(r"\d", new):
        return None
    if (re.fullmatch(r"\d+\.\d+", new) and old.replace(",", ".") == new
            and (len(new.split(".")[1]) != 3 or old.startswith("0,"))
            and ctx.number_vote(index, new) and score >= .93):
        return new, "decimal_separator", weights
    # A speck between a separator and a letter can be read as a second
    # separator. Require the same boundary elsewhere in this row or column.
    boundary = re.search(r"([A-Za-z])([_/])\.(?=[A-Za-z])", old)
    if (boundary and score >= .95 and old[:boundary.end()-1] + old[boundary.end():] == new
            and any(sum(bool(re.search(r"[A-Za-z]" + boundary[2] + r"[A-Za-z]", s)) for s in group) >= 2
                    for group in ctx.peers(index))):
        return new, "extra_mark", weights
    if (len(old) == len(new) >= 5 and score >= .91
            and min(score, prior["local_confidence"]) >= (cell["ocr_confidence"] or 0)+.025
            and old.isalpha() and new.isalpha() and old.istitle() == new.istitle()
            and old.lower() != new.lower() and not old.isupper()
            and sum(x != y for x, y in zip(old, new)) == 1):
        return new, "letter", weights
    return None


def refine(table, rows, points, *, mode="beam", enhanced=True, protect=True):
    """Freeze all input evidence. Save each decision without changing the layout."""
    if mode not in ("guard", "greedy", "beam"):
        raise ValueError("Unknown character fusion mode")
    result = deepcopy(table)
    cells = table["cells"]
    ctx = TableContext(cells)
    candidates = {}
    for row in rows:
        index = row["index"]
        if index in candidates or not 0 <= index < len(cells) or not row["lines"]:
            raise ValueError("Duplicate, invalid or empty character candidate")
        candidates[index] = row["lines"]
    views = VIEWS if enhanced else ("plain",)
    styles = {} if mode == "guard" else _operator_style(cells, candidates, mode == "greedy", views)
    counts = Counter()
    for i, cell in enumerate(cells):
        old = cell["text"]
        prior = cell.get("second_pass", {})
        if protect and prior.get("accepted") and _unsafe_prior(prior, old):
            edit = prior["original"], "guard", []
        elif mode == "guard":
            continue
        elif i in points:
            edit = points[i], "point_pixels", []
        elif i in styles:
            edit = styles[i], "operator_style", []
        elif i in candidates:
            edit = _select(i, cell, candidates[i], ctx, mode == "greedy", views)
        else:
            continue
        if not edit:
            counts["keep"] += 1
            continue
        new, reason, votes = edit
        fixed = result["cells"][i]
        fixed["character_review"] = {"before": old, "previous_confidence": cell["ocr_confidence"],
                                     "reason": reason, "view_support": votes}
        fixed["text"] = new
        # Relative path masses are not OCR confidence estimates.
        fixed["ocr_confidence"] = prior.get("original_confidence") if reason == "guard" else None
        counts[reason] += 1
    result["character_ocr"] = {"mode": mode, "crops": len(candidates), "reviewed": sum(counts.values()),
                               "changed": sum(counts.values()) - counts["keep"], "decisions": dict(counts)}
    return result
