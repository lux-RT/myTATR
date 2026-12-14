"""Audit paired scores and estimate F minus A uncertainty by source article."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from run_benchmark import read_json
from tatr_ocr.benchmark import METRICS


def article(name):
    return name.split("_table_")[0]


def _load(folder):
    tables = {}
    with (folder / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            variants = tables.setdefault(row["id"], {})
            arm = row["arm"]
            if arm in variants:
                raise ValueError(f'Duplicate arm {arm} for {row["id"]}')
            metrics = {name: float(row[name]) for name in METRICS}
            if (not all(0 <= v <= 1 for v in metrics.values())
                    or metrics["acc_con"] != int(metrics["grits_con"] == 1)
                    or (row["error"] and any(metrics.values()))):
                raise ValueError(f'Invalid scores for {row["id"]}')
            variants[arm] = dict(metrics, overlaps=int(row["overlaps"]), holes=int(row["holes"]),
                                 failure=bool(row["error"]))
    for name, arms in tables.items():
        if set(arms) != set("ABCDEF"):
            raise ValueError(f"Missing or unexpected arm for {name}")
        for arm, invariants in (("B", ["grits_top", "grits_con", "acc_con"]),
                                ("C", ["grits_top", "grits_loc"]), ("D", ["grits_top", "grits_loc"])):
            if any(arms[arm][key] != arms["A"][key] for key in invariants):
                raise ValueError(f"Unexpected change in {arm} for {name}")
        if any(arms[k]["holes"] or arms[k]["overlaps"] for k in "EF"):
            raise ValueError(f"Unresolved grid conflict for {name}")
    return tables


def _summarize(tables):
    if not tables:
        raise ValueError("No article-disjoint tables to analyze")
    groups = {}
    for arm in "ABCDEF":
        rows = [v[arm] for v in tables.values()]
        changes = [v[arm]["acc_con"] - v["A"]["acc_con"] for v in tables.values()]
        groups[arm] = {
            **{key: mean(row[key] for row in rows) for key in METRICS},
            "gained": changes.count(1), "lost": changes.count(-1),
            "exact_tables": int(sum(row["acc_con"] for row in rows)),
            "overlaps_tables": sum(row["overlaps"] > 0 for row in rows),
            "failures": sum(row["failure"] for row in rows),
        }
    # Resample articles once per replicate, keeping all paired table scores together.
    totals = {}
    for name, variants in tables.items():
        row = totals.setdefault(article(name), np.zeros(1 + len(METRICS)))
        row += [1, *(variants["F"][key] - variants["A"][key] for key in METRICS)]
    n = len(totals)
    rng = np.random.default_rng(42)
    boot = rng.multinomial(n, np.full(n, 1 / n), size=2000) @ np.array(list(totals.values()))
    interval = np.quantile(boot[:, 1:] / boot[:, :1], [.025, .975], axis=0)
    return {"tables": len(tables), "articles": n, "groups": groups,
            "paired_ci95": dict(zip(METRICS, interval.T.tolist()))}


def analyze(folder, prefix=0):
    config = read_json(folder / "config.json")
    tables = _load(folder)
    if len(tables) != config["count"] or not 0 <= prefix < len(tables):
        raise ValueError("Expected every image once per arm and a valid prefix")
    report = {"split": config["split"], "prefix": prefix, "all": _summarize(tables),
              "interval": "F minus A, paired article bootstrap, 2000 replicates, seed 42"}
    if prefix:
        if config["split"] != "val":
            raise ValueError("Only validation data may have a calibration prefix")
        names = list(tables)  # metrics.csv is written in frozen manifest order
        used = {article(name) for name in names[:prefix]}
        remainder = {name: tables[name] for name in names[prefix:]}
        independent = {name: v for name, v in remainder.items() if article(name) not in used}
        report["after_prefix"] = _summarize(remainder)
        report["other_articles"] = _summarize(independent)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--prefix", type=int, default=0, help="Validation images used to choose weights")
    args = parser.parse_args()
    print(json.dumps(analyze(args.results, args.prefix), indent=2, allow_nan=False))
