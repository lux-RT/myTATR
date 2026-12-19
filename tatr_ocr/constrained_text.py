"""Rescore visual hypotheses with observed glyphs and frozen row/column formats."""
from math import log
import re
from statistics import median

from .context_consistency import number_format

DASHES = "-−–—"
NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
PAIR = re.compile(rf"({NUMBER})\s*-\s*({NUMBER})")
INTERVAL = re.compile(rf"(?<![\w./−–\-])({NUMBER})(\s*)-(\s*)({NUMBER})(?![\w/−–\-]|\.\d)")
UNITS = re.compile(r"^(?:%|(?:wk|wks|years?|yrs?|months?|days?|hours?|min|kg|cm|mm|mg|ml)\b)", re.I)
MARKS = "-−–—.,'’′*†‡±%:;<>≤≥()[]/"
CONFUSABLE = ("1Il", "O0o", "5S", "8B", "aα", "μµ", "Δ∆", "x×", "’'′")


def compact(text):
    return "".join(text.split())


def isolated_change(old, new):
    """Locate one insertion or one replacement, never a deletion."""
    if len(new) not in (len(old), len(old)+1) or new == old:
        return None
    i = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), len(old))
    same = int(len(new) == len(old))
    if old[i+same:] != new[i+1:]:
        return None
    return i, old[i:i+same], new[i]


def interval(text, ctx, cell):
    """Do not turn leading signs, dates, serials or subtraction formulas into ranges."""
    if PAIR.fullmatch(text):
        return text.replace("-", "–")
    if not any(ch.isdigit() for ch in text) or "-" not in text:
        return text
    def replace(m):
        a, b = text[:m.start()].rstrip(), text[m.end():].lstrip()
        inside = (a.endswith("(") and b.startswith(")")) or (a.endswith("[") and b.startswith("]"))
        peer = cell is not None and any(
            sum(bool(INTERVAL.search(v)) or bool(re.search(r"\d–\d", v)) for v in group) >= 2
            for group in ctx.peers(cell))
        if (inside or (not a and UNITS.match(b)) or
                (peer and (not a or a.endswith((",", ":", "("))) and not b.startswith("="))):
            return m[0].replace("-", "–")
        return m[0]
    return INTERVAL.sub(replace, text)


def _decimal(text, glyphs, ctx, cell, bank, source, paths):
    if cell is None or not re.fullmatch(r"[0-9]{2,8}", text) or len(glyphs) != len(text)+1:
        return
    for j, g in enumerate(glyphs[1:-1], 1):
        if not g.foot or g.width > .75*median(c.width for c in glyphs):
            continue
        for mark in ".,":
            value = text[:j]+mark+text[j:]
            if not ctx.number_vote(cell, value):
                continue
            similar = bank.support(source, g, mark)
            if (similar >= .90 and len(value.split(mark)[1]) != 3) or paths.get(value, 0) >= .025:
                return value


def _signed(text, glyphs, ctx, cell, bank, source, paths):
    """Do not invent signed numbers based solely on other values in a column."""
    if cell is None or not re.fullmatch(r"[0-9]+(?:[.,]\d+)?%?", text):
        return
    if len(glyphs) != len(text)+1 or not glyphs[0].dash:
        return
    g = glyphs[0]
    widths = [c.width for c in glyphs[1:] if c.bottom-c.top > .6]
    if not widths or g.width < .5*median(widths):
        return
    for sign in ("−", "-"):
        value = sign+text
        support = bank.support(source, g, sign)
        found = any(sum(v.startswith(sign) and number_format(v) is not None
                        for v in peers) >= 2 for peers in ctx.peers(cell))
        if (support >= .91 and found) or paths.get(value, 0) >= .03:
            return value


def _candidates(old, line):
    """Include low-mass single-mark paths even if the global beam pruned them."""
    masses = {s: p for s, p in line["paths"] if s}
    peaks = [(ch, center) for ch, center, _ in line["peaks"] if ch.strip()]
    if len(old) == len(peaks) and "".join(ch for ch, _ in peaks) == old:
        for time, step in line["frames"]:
            pos = (time+.5) / line["steps"]
            if pos > 1.02:
                continue
            j = sum(x < pos-.001 for _, x in peaks)
            current = "" if step[0][0] == "blank" else step[0][0]
            if current and (j >= len(old) or old[j] != current):
                continue
            if current and abs(peaks[j][1]-pos) > .01:
                continue
            for mark, p in step[1:]:
                if not mark or mark not in MARKS or p < .015:
                    continue
                new = old[:j]+mark+old[j+int(bool(current)):]
                masses.setdefault(new, .25*p)
    return masses


def _same_class(a, b):
    return any(a in chars and b in chars for chars in CONFUSABLE)


def _minus(text, glyphs):
    """A mathematical minus spans a full digit and is centred on its midline.

    Reject leading hyphens on codes and all touching or partial components.
    """
    if not re.fullmatch(r"-\d+(?:\.\d+)?%?", text) or len(glyphs) != len(text):
        return
    dash = glyphs[0]
    digits = [g for ch, g in zip(text, glyphs) if ch.isdigit() and ch != "1"]
    if not dash.dash or not digits:
        return
    h, w = median(g.height for g in digits), median(g.width for g in digits)
    if (.34 <= (dash.top+dash.bottom)/2 <= .68 and dash.height <= .28*h
            and max(.67*h, 1.02*w) <= dash.width <= 1.22*h):
        return "−"+text[1:]


def decide(source, token, line, glyphs, ctx, cell, bank):
    """Return at most one edit per line, plus a reason for uncertain cases."""
    old = token["text"]
    ranged = interval(old, ctx, cell)
    if ranged != old:
        return ranged, "interval", None
    minus = _minus(old, glyphs)
    if minus and cell is not None and (ctx.number_vote(cell, minus) or ctx.format_vote(cell, minus)):
        return minus, "minus_ink", None
    candidates = _candidates(old, line)
    for test, reason in ((_signed, "leading_ink"), (_decimal, "decimal_ink")):
        choice = test(old, glyphs, ctx, cell, bank, source, candidates)
        if choice:
            return choice, reason, None
    base = compact(old)
    if not base or cell is None:
        return old, None, None
    scores = []
    for value, p in candidates.items():
        new = compact(value)
        edit = isolated_change(base, new)
        if edit is None or p < .005 or len(new) != len(glyphs):
            continue
        j, a, b = edit
        glyph = glyphs[j]
        if not glyph.matches(b) or not (b in MARKS or (a and _same_class(a, b))):
            continue
        if a.isdigit() and a != b:
            continue
        if b.isdigit() and not (a and ctx.number_vote(cell, value)):
            continue
        if a in DASHES and a and b not in DASHES:
            continue
        if a and a not in MARKS and b in MARKS:
            continue
        repeated = ctx.repeated(cell, value)
        formatted = ctx.format_vote(cell, value)
        vote = repeated or formatted
        visual = bank.support(source, glyph, b)
        previous = bank.support(source, glyph, a) if a else 0.
        if not a and b in DASHES + ".,+±" and any(c.isdigit() for c in new):
            if not vote or visual < .88:
                continue
        if a and b in ".," and not ctx.number_vote(cell, value):
            continue
        if b in DASHES and a and not vote:
            continue
        if a and not (vote or (visual >= .925 and visual-previous >= .14)):
            continue
        if not a and visual < .86 and not (p >= .12 and vote):
            continue
        if value.count(" ") != old.count(" ") and not repeated:
            continue
        # Log path odds with explicit visual and contextual margins. Correlated
        # views are never counted as independent model votes.
        odds = log(max(1e-6, p)/max(.08, candidates.get(old, .5)))
        shape = 2.1*max(0., visual-previous)
        score = odds + shape + 1.8*repeated + 1.15*formatted + .65*(not a)
        if score >= .36:
            scores.append((score, value))
    scores.sort(reverse=True)
    if scores and (len(scores) == 1 or scores[0][0] - scores[1][0] > .5):
        return scores[0][1], "ctc_visual", None
    review = None
    if scores:
        review = "competing_paths"
    elif token["confidence"] < .85:
        review = "weak_line"
    elif any(p > .22 and compact(s) != base for s, p in line["paths"]):
        review = "uncertain_text"
    return old, None, review
