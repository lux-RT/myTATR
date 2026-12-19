"""Estimate document frequencies for short printed vocabulary from training papers."""
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re
import sqlite3

from run_benchmark import read_json, write_json

TERM = re.compile(r"[A-Za-z][A-Za-z′'α-ω]{1,23}")


def build(corpus, out):
    info = read_json(corpus/"corpus.json")
    if info["split"] != "train":
        raise ValueError("Expected training papers")
    with sqlite3.connect((corpus/"training.db").resolve().as_uri()+"?mode=ro", uri=True) as db:
        names = [k for k, in db.execute("SELECT id FROM samples ORDER BY id")]
        if sha256("\n".join(names).encode()).hexdigest() != info["ids_sha256"]:
            raise ValueError("Training IDs changed")
        counts, papers = Counter(), set()
        for name in names:
            paper = name.split("_table_")[0]
            if int(sha256(paper.encode()).hexdigest()[:8], 16) % 10 == 0 or paper in papers:
                continue
            words = json.loads(db.execute("SELECT words FROM samples WHERE id=?", (name,)).fetchone()[0])
            counts.update(set(m.group() for w in words for m in TERM.finditer(w["text"])))
            papers.add(paper)
    terms = {s: counts[s] for s in sorted(counts) if counts[s] >= 8}
    print(len(papers), "training papers,", len(terms), "frequent terms", flush=True)
    write_json(out, dict(training_papers=len(papers), corpus=info["ids_sha256"], terms=terms))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    build(**vars(p.parse_args()))
