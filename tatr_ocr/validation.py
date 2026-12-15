"""An article-disjoint validation sample selected without examining predictions."""
import csv
from pathlib import Path
import random

from run_benchmark import ROOT, read_json, sha


def article(name):
    return name.split("_table_")[0]


def choose_unseen(ids, excluded, count, seed):
    population = sorted(ids)
    if len(set(population)) != len(population) or count <= 0:
        raise ValueError("Expected unique table IDs and a positive count")
    random.Random(seed).shuffle(population)
    chosen, seen = [], set(excluded)
    for name in population:
        paper = article(name)
        if paper not in seen:
            chosen.append(name)
            seen.add(paper)
            if len(chosen) == count:
                return chosen
    raise ValueError("Insufficient unseen articles for this validation sample")


def validation_sample(ids, count, seed):
    sources = ["docs/benchmark-1000/manifest.json", "docs/postprocessing/validation/manifest.json",
               "docs/layout-refinement/holdout/metrics.csv", "sample_images/manifest.json"]
    prior = [s["id"] for path in sources[:2] for s in read_json(ROOT / path)["samples"]]
    with (ROOT / sources[2]).open(encoding="utf-8-sig", newline="") as stream:
        # Only table IDs are used. Exclude every article from the previous holdout.
        prior.extend({row["id"] for row in csv.DictReader(stream)})
    prior.extend(Path(s["source_file"]).stem for s in read_json(ROOT / sources[3])["samples"])
    excluded = set(map(article, prior))
    chosen = choose_unseen(ids, excluded, count, seed)
    return chosen, {
        "sampling": "Shuffle sorted val IDs with random.Random(seed), take first unseen table per article",
        "excluded_articles": len(excluded), "excluded_sources": {p: sha(ROOT / p) for p in sources},
        "overlap_articles": len(set(map(article, chosen)) & excluded),
    }
