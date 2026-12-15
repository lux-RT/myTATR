"""Conservative, auditable fusion of whole-table and cropped-line OCR."""
from collections import Counter
from copy import deepcopy
from difflib import SequenceMatcher
from math import isfinite
import re

from .context_consistency import TableContext, number_format


def _spaces(text):
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    return {i - n for n, i in enumerate(spaces)}


def _spacing_candidate(old, local):
    """Retain observed word breaks and complete one-sided binary-operator gaps."""
    if old == local or old.replace(" ", "") != local.replace(" ", "") or "  " in local:
        return local
    if not _spaces(old).issubset(_spaces(local)):
        return local
    # Only change white space. At least one side must have a detected gap.
    return re.sub(r"(?<=[\w)])(?: ([±=]) *|([±=]) +)(?=[\w(])",
                  lambda m: " " + (m[1] or m[2]) + " ", local)


def _choice(index, old, prior, local, score, ctx):
    if not local or score < .78:
        return "weak"
    if not old:
        # A recognizer forced to read the border of a blank cell often returns
        # a single punctuation mark, sometimes with very high confidence.
        if score >= .97 and local.isdigit() and ctx.number_vote(index, local):
            return "fill"
        if score >= .90 and len(local) >= 2 and any(c.isalnum() for c in local):
            return "fill"
        return "empty"
    if old.replace(" ", "") == local.replace(" ", ""):
        # Do not remove already observed word boundaries.
        additions = _spaces(local) - _spaces(old)
        compact = local.replace(" ", "")
        splits_number = any(compact[p-1:p+1].isdigit() for p in additions)
        if additions and not splits_number and _spaces(old) < _spaces(local) and "  " not in local:
            return "spacing"
        return "preserve_spacing"
    if number_format(old) and number_format(local):
        if (re.fullmatch(r"[+\-−]?\d+\.\d+%?", local) and local.replace(".", "") == old
                and score >= .84 and ctx.number_vote(index, local)):
            return "decimal"
        # Losing a decimal, changing digits or moving a sign can silently change
        # the order of magnitude. Confidence alone cannot justify that.
        return "protect_number"
    if re.findall(r"\d", old) != re.findall(r"\d", local):
        return "protect_digits"
    if (re.findall(r"[+\-−–—±]", old) != re.findall(r"[+\-−–—±]", local)
            or (any(c.isdigit() for c in old) and len(local.strip()) < len(old.strip()))):
        return "protect_marks"
    if score >= .89 and len(local) >= len(old) and ctx.repeated(index, local) and score >= prior - .025:
        return "repeated"
    # A missing word separator may be read as a letter in both occurrences
    # of a repeated label. Check independent uses of the same separator.
    if (score >= .95 and score >= prior - .02 and len(local) == len(old)
            and not any(x.isdigit() for x in old)):
        edits = [(a, b) for a, b in zip(old, local) if a != b]
        if len(edits) == 1 and edits[0][0].isalpha() and edits[0][1] in "/:":
            if any(old in peers and sum(edits[0][1] in x for x in peers) >= 2
                   for peers in ctx.peers(index)):
                return "separator"
    if score >= .9 and score >= prior - .03 and ctx.format_vote(index, local):
        return "format"
    if (score >= .97 and score - prior >= .04 and len(local) >= max(5, len(old)+1)
            and SequenceMatcher(None, old, local, autojunk=False).ratio() >= .72
            and old.isalpha() and local.isalpha() and old.lower() != local.lower()):
        return "word"
    return "insufficient"


ACCEPT = frozenset({"fill", "spacing", "decimal", "repeated", "separator", "format",
                    "word", "confidence"})


def combine(table, candidates, *, policy="context"):
    """Freeze peer statistics; never feed a changed cell into another decision."""
    if policy not in ("confidence", "context"):
        raise ValueError("Unknown fusion policy")
    result = deepcopy(table)
    ctx = TableContext(table["cells"])
    counts = Counter()
    seen = set()
    for sample in candidates:
        index = sample["index"]
        if not 0 <= index < len(result["cells"]) or index in seen:
            raise ValueError("Duplicate or invalid cell candidate")
        seen.add(index)
        lines = sample["lines"]
        if not lines or not all(isfinite(z["confidence"]) and 0 <= z["confidence"] <= 1 for z in lines):
            raise ValueError("Empty or invalid line candidate")
        cell = result["cells"][index]
        old, prior = cell["text"], cell["ocr_confidence"] or 0.
        local = " ".join(z["text"] for z in lines).strip()
        # A partial read of a multiline cell is not an alternative to its full text.
        score = min(z["confidence"] for z in lines)
        proposed = _spacing_candidate(old, local) if policy == "context" else local
        if proposed == old and local == old:
            counts["agree"] += 1
            continue
        if policy == "confidence":
            reason = "confidence" if local and score > prior else "lower"
        else:
            reason = _choice(index, old, prior, proposed, score, ctx)
        accepted = reason in ACCEPT
        counts[reason] += 1
        cell["second_pass"] = {"original": old, "original_confidence": cell["ocr_confidence"],
                               "local": local, "local_confidence": score,
                               "proposed": proposed, "accepted": accepted, "reason": reason, "lines": lines}
        if accepted:
            cell["text"] = proposed
            cell["ocr_confidence"] = score
    result["cell_ocr"] = {"policy": policy, "reviewed": len(seen), "decisions": dict(counts),
                          "changed": sum(counts[k] for k in ACCEPT)}
    return result
