"""Learn highly consistent printed forms from training papers, independent of validation."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from run_benchmark import read_json, sha, write_json


# Group only known OCR confusions. Digits are immutable in numerical operands.
FAMILIES = ("'’′", "μµ", "Δ∆", "×x", "lI1", "O0", "αa", "βB8", "S5", "-–—−", "°º")
SUBS = {c: family[0] for family in FAMILIES for c in family}
DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
UNIT = re.compile(r"([a-zA-Zμµ]{1,5})([0123456789"+DIGITS+"])")
WORD = re.compile(r"[a-zA-Z0-9’′'αβΔ∆μµ×°º⁰¹²³⁴⁵⁶⁷⁸⁹–−—\-]+")
QUOTE = re.compile("['’′]")
LEX = str.maketrans(SUBS)


def contexts(s):
    """Return an observable lookup key, its offsets, and the original rendering."""
    for m in WORD.finditer(s):
        w = m.group()
        if 2 <= len(w) <= 25 and sum(c.isalpha() for c in w) >= 2:
            yield "w"+w.translate(LEX), m.start(), m.end(), w
    for m in QUOTE.finditer(s):
        i = m.start()
        def kind(c):
            return "A" if c.isupper() else "a" if c.islower() else "D" if c.isnumeric() else "_"
        key = "q"+kind(s[i-1] if i else "")+kind(s[i+1:i+2])
        yield key, i, i+1, s[i]
    for m in UNIT.finditer(s):
        digit = m[2]
        tail = str(DIGITS.index(digit)) if digit in DIGITS else digit
        yield "u"+m[1]+tail, m.start(2), m.end(2), digit


def propose(text, model):
    chosen = list(text)
    locked = set()
    for key, left, right, fragment in contexts(text):
        if key not in model or locked.intersection(range(left, right)):
            continue
        suggested = model[key][0]
        if len(suggested) != len(fragment) or suggested == fragment:
            continue
        diff = [(x, y) for x, y in zip(fragment, suggested) if x != y]
        if len(diff) != 1:
            continue
        old, new = diff[0]
        if key.startswith("u"):
            if old not in DIGITS or new != str(DIGITS.index(old)):
                continue
        elif key.startswith("q"):
            if old != "'" or new not in ("′", "’"):
                continue
        else:
            if old.translate(LEX) != new.translate(LEX):
                continue
            if new.isnumeric() or (old.isnumeric() and (len(fragment) < 4 or
                                                       sum(t.isnumeric() for t in fragment) > 1)):
                continue
            if old in "-–—−" and not re.search(r"[A-Za-z][-–—−][A-Za-z]", fragment):
                continue
            if old in "’′μΔ×αβ":
                continue
        chosen[left:right] = suggested
        locked.update(range(left, right))
    return "".join(chosen)


def build(corpus, out):
    info = read_json(corpus/"corpus.json")
    votes, hold = defaultdict(Counter), Counter()
    if info["split"] != "train":
        raise ValueError("Not training data")
    with sqlite3.connect((corpus/"training.db").resolve().as_uri()+"?mode=ro", uri=True) as db:
        names = [k for k, in db.execute("SELECT id FROM samples ORDER BY id")]
        if sha256("\n".join(names).encode()).hexdigest() != info["ids_sha256"]:
            raise ValueError("Invalid corpus")
        seen = set()
        for name in names:
            paper = name.split("_table_")[0]
            if paper in seen:
                continue
            seen.add(paper)
            sampled = int(sha256(paper.encode()).hexdigest()[:8], 16) % 10 == 0
            words = json.loads(db.execute("SELECT words FROM samples WHERE id=?", (name,)).fetchone()[0])
            unique = {w["text"] for w in words}
            if sampled:
                hold.update(unique)
                continue
            for key, label in sorted({(k, v) for text in unique for k, _, _, v in contexts(text)}):
                votes[key][label] += 1
    chosen = {}
    for key in sorted(votes):
        values = votes[key]
        label, count = values.most_common(1)[0]
        threshold = {"w": .99, "q": .80, "u": .99}[key[0]]
        minimum = {"w": 24, "q": 40, "u": 20}[key[0]]
        if count >= minimum and count >= threshold * values.total():
            chosen[key] = [label, count, values.total()]
    rewrites = sum(n for term, n in hold.items() if term != propose(term, chosen))
    info = dict(corpus=info["ids_sha256"], reader=sha(__file__), entries=chosen,
                held_words=hold.total(), altered_clean_words=rewrites)
    write_json(out/"style.json", info)
    print(len(chosen), "priors. Holdout clean words changed:", rewrites, "/", hold.total())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    build(**vars(parser.parse_args()))
