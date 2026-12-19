"""Aggregate a single locked run and compare it with the published G results."""
from collections import Counter
import csv
import json
from math import comb
from pathlib import Path

import numpy as np

from preprocess_ocr import MANIFEST
from run_benchmark import ROOT, read_json, sha, write_json
from table_readout import check

TEMPLATE = ROOT/"scripts/enhanced-report.html.in"
DEFAULT_REPORT = ROOT/"docs/table-ocr-enhancement"
TEXT = {"id", "category", "result_kind", "ocr_kind", "actions"}


def published():
    base = ROOT/"docs/ocr-preprocessing"
    prev = ROOT/"docs/ocr-recheck"
    digest = read_json(prev/"config.json")
    check(sha(base/"metrics.csv") == digest["baseline_csv"], "Original OCR scores changed")
    check(sha(prev/"metrics.csv") == digest["csv"]["metrics.csv"], "Previous G scores changed")

    def select(folder, arm):
        with (folder/"metrics.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["arm"] == arm]
        check(len(rows) == len({r["id"] for r in rows}) == 1000, folder)
        return {r["id"]: r for r in rows}
    return select(base, "native"), select(prev, "G")


def validate(rows):
    expected = read_json(MANIFEST)["samples"]
    check(len(rows) == len(expected) == 1000, "Expected every validation table")
    check(len({r["id"].split("_table_")[0] for r in rows}) == len(rows), "Duplicate paper")
    native, prev = published()
    for s, r in zip(expected, rows, strict=True):
        k = r["id"]
        a, g = native[k], prev[k]
        check((r["index"], k) == (s["index"], s["id"]), "Different validation order")
        for field, name, old in (("raw_exact", "ocr_exact", a), ("raw_cells", "ocr_exact_cells", a),
                                 ("raw_missing", "symbol_missing", a), ("raw_extra", "symbol_extra", a),
                                 ("previous_exact", "acc_con", g), ("previous_matched", "matched_cells", g),
                                 ("reference_cells", "reference_cells", g)):
            check(r[field] == int(old[name]), f"Mismatch in {field} for {k}")
        check(a["category"] == g["category"] == r["category"], k)
        check(r["raw_exact"] == int(g["ocr_exact"]), k)
        check(r["ocr_exact"] == int(r["ocr_kind"] == "exact") == int(r["ocr_wrong"] == 0), k)
        check(r["acc_con"] == int(r["result_kind"] == "exact"), k)
        check(r["strict_table"] <= r["acc_con"] and r["strict_table"] <= r["same_layout"], k)
        check(0 <= r["matched_cells"] <= r["reference_cells"], k)
        check(0 <= r["ocr_exact_cells"] <= r["reference_cells"], k)
        check(r["ocr_exact_cells"] - r["raw_cells"] == r["ocr_fixed"] - r["ocr_broken"], k)
        check(r["one_cell_off"] == int(r["wrong_cells"] == 1), k)
        check(r["final_one_edit"] <= r["one_cell_off"] and r["ocr_one_edit"] <= int(r["ocr_wrong"] == 1), k)
        check(r["same_layout"] == int(r["wrong_cells"] >= 0), k)
        check(r["changed"] == sum(json.loads(r["actions"]).values()), k)


def compare(rows, before, after):
    return {"before": sum(r[before] for r in rows), "after": sum(r[after] for r in rows),
            "gained": sum(r[after] and not r[before] for r in rows),
            "lost": sum(r[before] and not r[after] for r in rows)}


def uncertainty(rows, *, seed=20261219, iterations=20000):
    """Resample papers in pairs. Always recompute the cell denominator."""
    values = np.asarray([(r["ocr_exact"]-r["raw_exact"], r["acc_con"]-r["previous_exact"],
                          r["matched_cells"]-r["previous_matched"], r["reference_cells"])
                         for r in rows], dtype=np.int64)
    n = len(rows)
    rng = np.random.default_rng(seed)
    draws = []
    for i in range(0, iterations, 250):
        sample = rng.integers(n, size=(min(iterations-i, 250), n))
        totals = values[sample].sum(axis=1)
        draws.append(100*totals[:, :3]/np.column_stack([np.full((len(sample), 2), n), totals[:, 3]]))
    intervals = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    output = {"seed": seed, "iterations": iterations}
    for j, k in enumerate(("ocr", "table", "cells")):
        low, high = intervals[:, j]
        item = {"lo_pp": round(float(low), 4), "hi_pp": round(float(high), 4)}
        if j < 2:
            positive = int((values[:, j] > 0).sum())
            negative = int((values[:, j] < 0).sum())
            size = positive+negative
            tail = sum(comb(size, p) for p in range(min(positive, negative)+1))
            item["paired_exact_p"] = round(min(1., (2*tail)/(1 << size)), 10)
        output[k] = item
    return output


def summarize(rows):
    def distribution(data, key):
        return dict(sorted(Counter(r[key] for r in data).items()))
    def count(k):
        return sum(r[k] for r in rows)
    def stats(group):
        return {key: sum(r[key] for r in group) for key in
                ("raw_exact", "ocr_exact", "previous_exact", "acc_con", "matched_cells", "reference_cells")}
    actions = Counter()
    for row in rows:
        actions.update(json.loads(row["actions"]))
    lost = [r for r in rows if r["ocr_exact"] and not r["acc_con"]]
    result = {"tables": len(rows), "paired": uncertainty(rows), "ocr": compare(rows, "raw_exact", "ocr_exact"),
              "table": compare(rows, "previous_exact", "acc_con"),
              "passage": compare(rows, "ocr_exact", "acc_con"),
              "ocr_kinds": distribution(rows, "ocr_kind"), "final_kinds": distribution(rows, "result_kind"),
              "missed_after_ocr_pass": distribution(lost, "result_kind"),
              "ocr_one_cell_off": sum(r["ocr_wrong"] == 1 for r in rows),
              "review_tables": sum(bool(r["review"]) for r in rows),
              "edits": dict(actions), "changed_tables": sum(bool(r["changed"]) for r in rows),
              "category": {k: stats([r for r in rows if r["category"] == k]) for k in ("simple", "complex")}}
    for k in ("reference_cells", "previous_matched", "matched_cells", "raw_cells", "ocr_exact_cells",
              "ocr_fixed", "ocr_broken", "strict_table", "one_cell_off", "one_symbol_short",
              "ocr_one_edit", "final_one_edit",
              "raw_missing", "raw_extra", "symbol_count", "symbol_missing", "symbol_extra",
              "unknown_alphabet", "replacement_char", "local_probes", "review", "templates", "changed",
              "ocr_stream_exact", "symbol_exact", "ocr_covered", "same_layout", "reviewed_cells"):
        result[k] = count(k)
    return result


def render(rows, summary, path, cases=None):
    payload = json.dumps(dict(rows=rows, totals=summary, examples=cases or {}), ensure_ascii=False,
                         allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    markup = TEMPLATE.read_text(encoding="utf-8")
    check(markup.count("{{DATA}}") == 1, "Missing report insertion point")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(markup.replace("{{DATA}}", payload), encoding="utf-8", newline="\n")


def report(rows, folder, config, local_html, cases):
    validate(rows)
    summary = summarize(rows)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(folder/"summary.json", summary)
    render(rows, summary, folder/"report.html")
    render(rows, summary, local_html, cases)
    files = {k: sha(folder/k) for k in ("metrics.csv", "report.html")}
    write_json(folder/"config.json", dict(config, artifacts=files))
    return summary


def verify(folder):
    config = read_json(folder/"config.json")
    check(sha(MANIFEST) == config["validation_manifest"], "Changed validation selection")
    for name, digest in config["artifacts"].items():
        check(sha(folder/name) == digest, name)
    for name, digest in config["sources"].items():
        check(sha(ROOT/name) == digest, name)
    with (folder/"metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = [{k: v if k in TEXT else int(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    validate(rows)
    summary = summarize(rows)
    check(summary == read_json(folder/"summary.json"), "Summary drift")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, default=DEFAULT_REPORT)
    summary = verify(parser.parse_args().verify)
    print(f"Verified {summary['tables']} tables, {summary['reference_cells']} nonempty cells.")
