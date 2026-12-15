"""Verify paired scores and exports against the published F arm, by sample ID."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from run_benchmark import read_json, sha, write_json
from run_cell_benchmark import POLICIES
from tatr_ocr.benchmark import METRICS, check_config
from tatr_ocr.export import html_document, table_csv


def paired_interval(records):
    groups = {}
    for record in records:
        article = record["id"].split("_table_")[0]
        scores = record["scores"]
        row = groups.setdefault(article, np.zeros(3))
        row += [1, *(scores["context"][k]-scores["baseline"][k] for k in ("acc_con", "grits_con"))]
    counts = np.array(list(groups.values()))
    rng = np.random.default_rng(42)
    n = len(counts)
    totals = rng.multinomial(n, np.full(n, 1/n), size=2000) @ counts
    intervals = np.quantile(totals[:, 1:] / totals[:, :1], [.025, .975], axis=0)
    return {"articles": n, "seed": 42, "replicates": 2000,
            "context_minus_baseline_95": dict(zip(("acc_con", "grits_con"), intervals.T.tolist()))}


def audit(folder, previous):
    count = read_json(folder / "config.json")["count"]
    with previous.open(encoding="utf-8-sig", newline="") as f:
        references = [r for r in csv.DictReader(f) if r["arm"] == "F"][:count]
    check_config(len({row["id"] for row in references}), count)
    with (folder / "metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check_config(len(rows), len(POLICIES)*count)
    records, transitions = [], []
    trend = Counter()
    for index, reference in enumerate(references, 1):
        name = reference["id"]
        record = read_json(folder / "records" / (name + ".json"))
        check_config([record["index"], record["id"]], [index, name])
        scores = record["scores"]
        for k in METRICS:
            check_config(scores["baseline"][k], float(reference[k]))
        for j, arm in enumerate(POLICIES):
            row = rows[(index-1)*len(POLICIES)+j]
            check_config([row["id"], row["arm"], int(row["index"])], [name, arm, index])
            for k in METRICS:
                check_config(scores[arm][k], float(row[k]))
            check_config(scores[arm]["acc_con"], int(scores[arm]["grits_con"] == 1))
        old, new = scores["baseline"], scores["context"]
        diff = new["grits_con"] - old["grits_con"]
        trend["improved" if diff > 0 else "declined" if diff < 0 else "unchanged"] += 1
        exports = folder / "combined"
        saved = read_json(exports / (name + ".json"))
        check_config([saved["id"], saved["metrics"]], [name, new])
        table = saved["table"]
        check_config(table["cell_ocr"], record["audit"])
        check_config((exports / (name + ".csv")).read_bytes(),
                     table_csv(table).encode("utf-8-sig"))
        check_config((exports / (name + ".html")).read_text(encoding="utf-8"),
                     html_document(name, table).replace("\r\n", "\n"))
        reasons = Counter()
        for cell in table["cells"]:
            decision = cell.get("second_pass")
            if decision:
                selected = "proposed" if decision["accepted"] else "original"
                check_config(cell["text"], decision[selected])
                if decision["accepted"]:
                    reasons[decision["reason"]] += 1
        check_config(sum(reasons.values()), record["audit"]["changed"])
        if old["acc_con"] != new["acc_con"]:
            transitions.append({"index": index, "id": name, "category": record["category"],
                                "transition": "gained" if new["acc_con"] else "lost",
                                "edits": dict(reasons)})
        records.append(record)
    summary = read_json(folder / "summary.json")
    for arm in POLICIES:
        check_config(sum(r["scores"][arm]["acc_con"] for r in records), summary["all"][arm]["exact"])
    return {"verified_tables": len(records), "verified_exports": 3*len(records),
            "previous_metrics_sha256": sha(previous), "metrics_sha256": sha(folder / "metrics.csv"),
            "content_similarity": dict(trend), "transitions": transitions, **paired_interval(records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("previous_metrics", type=Path)
    args = parser.parse_args()
    checks = audit(args.results, args.previous_metrics)
    write_json(args.results / "audit.json", checks)
    print(checks["verified_tables"], checks["content_similarity"], checks["context_minus_baseline_95"])
