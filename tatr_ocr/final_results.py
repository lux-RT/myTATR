"""Paired final-test statistics. Each row is a distinct source article."""
import csv
import math
from statistics import mean, median

import numpy as np

from run_benchmark import emit, read_json, sha, write_json
from .benchmark import METRICS, summarize
from .cell_metrics import CELL_FIELDS, percent, rates
from .validation import article


MODES = ("original", "latest")
GROUPS = {"all": "全部", "simple": "简单表", "complex": "复杂表"}
SCORES = {"cell_match": "非空单元格完全匹配率", "cell_precision": "单元格精确率",
          "cell_f1": "单元格 F1", "grits_top": "GriTS Top", "grits_con": "GriTS Con",
          "grits_loc": "GriTS Loc", "acc_con": "整表全对率 AccCon"}
STAGES = ("structure", "ocr", "original_fusion", "table_fusion", "local", "combine",
          "character", "refine")
RESAMPLES = 20000
SEED = 42


def intervals(rows, replicates=RESAMPLES):
    """Recompute ratios of totals on the same draw for both versions."""
    counts = np.array([[r["original"]["cell_scores"]["reference_cells"],
                        *(r[k]["cell_scores"]["matched_cells"] for k in MODES)] for r in rows],
                      dtype=np.int64)
    n = len(rows)
    rng = np.random.default_rng(SEED)
    blocks = []
    for start in range(0, replicates, 128):
        size = min(128, replicates - start)
        batch = rng.integers(n, size=(size, n)) + n * np.arange(size)[:, None]
        weights = np.bincount(batch.ravel(), minlength=n*size).reshape(size, n)
        totals = weights @ counts
        totals = totals[totals[:, 0] > 0]
        blocks.append(totals[:, 1:] / totals[:, :1])
    ratios = np.concatenate(blocks)
    if not len(ratios):
        raise ValueError("No nonempty reference cells")
    def limits(values):
        return np.quantile(values, [.025, .975]).tolist()
    return {"original": limits(ratios[:, 0]), "latest": limits(ratios[:, 1]),
            "delta_pp": limits(100 * (ratios[:, 1] - ratios[:, 0]))}


def validate(records, manifest):
    ids = [r["id"] for r in records]
    if (manifest["split"] != "test" or manifest["overlap_articles"] != 0
            or ids != [s["id"] for s in manifest["samples"]]
            or len(ids) != manifest["count"] or len(set(map(article, ids))) != len(ids)):
        raise ValueError("Test articles must be unique, unseen and in manifest order")
    for i, row in enumerate(records, 1):
        if row["index"] != i or row["category"] not in ("simple", "complex"):
            raise ValueError("Invalid test row index or category")
        before, after = [row[m]["cell_scores"] for m in MODES]
        fixed, broken = row["fixed"], row["broken"]
        if (before["reference_cells"] != after["reference_cells"] or
                fixed - broken != after["matched_cells"] - before["matched_cells"] or
                not 0 <= fixed <= after["matched_cells"] or not 0 <= broken <= before["matched_cells"]):
            raise ValueError(f"Unpaired cells for {row['id']}")
        times = row["seconds"]
        if any(not math.isfinite(times[k]) or times[k] < 0 for k in STAGES):
            raise ValueError("Invalid stage time")
        for mode, scores in zip(MODES, (before, after), strict=True):
            stages = ["structure", "ocr", "original_fusion"] if mode == "original" else [
                k for k in STAGES if k != "original_fusion"]
            if not math.isclose(row[mode]["seconds"], sum(times[k] for k in stages)):
                raise ValueError("Stage timing mismatch")
            if scores != rates(scores["matched_cells"], scores["reference_cells"], scores["predicted_cells"]):
                raise ValueError("Inconsistent cell counts")
            if row[mode]["error"] and (scores["predicted_cells"] or any(row[mode]["metrics"].values())):
                raise ValueError("Failed predictions must score zero")


def summarize_final(records, manifest):
    validate(records, manifest)
    summary = {"split": "test", "seed": manifest["seed"], "count": manifest["count"],
               "bootstrap": {"unit": "article", "cell_replicates": RESAMPLES, "seed": SEED}}
    for mode in MODES:
        inputs = [{"id": r["id"], "category": r["category"], **r[mode]} for r in records]
        summary[mode] = summarize(inputs, len(records))
    summary["paired"] = {}
    for group in GROUPS:
        rows = [r for r in records if group == "all" or r["category"] == group]
        if not rows:
            continue
        before, after = [summary[m][group] for m in MODES]
        for mode, data in zip(MODES, (before, after), strict=True):
            times = [r[mode]["seconds"] for r in rows]
            data["seconds"] = {"mean": mean(times), "median": median(times),
                               "p95": float(np.quantile(times, .95)), "max": max(times)}
        diffs = [r["fixed"] - r["broken"] for r in rows]
        paired = {"net": sum(diffs), "fixed": sum(r["fixed"] for r in rows),
                  "broken": sum(r["broken"] for r in rows), "improved": sum(v > 0 for v in diffs),
                  "unchanged": diffs.count(0), "regressed": sum(v < 0 for v in diffs),
                  "mean_stage_seconds": {k: mean(r["seconds"][k] for r in rows) for k in STAGES},
                  "delta_pp": {}, "relative_pct": {}}
        for key in SCORES:
            old, new = before[key], after[key]
            delta = None if old is None or new is None else 100*(new-old)
            paired["delta_pp"][key] = delta
            paired["relative_pct"][key] = delta/old if old and delta is not None else None
        if before["reference_cells"]:
            paired["cell_ci95"] = intervals(rows)
        summary["paired"][group] = paired
    return summary


def write_metrics(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        columns = (*CELL_FIELDS, *METRICS, "seconds", "error")
        writer.writerow(["index", "id", "category", *(m + "_" + k for m in MODES for k in columns),
                         "fixed", "broken", *(k + "_seconds" for k in STAGES)])
        for row in records:
            fields = [row["index"], row["id"], row["category"]]
            for mode in MODES:
                data = row[mode]
                fields.extend([*(data["cell_scores"][k] for k in CELL_FIELDS),
                               *(data["metrics"][k] for k in METRICS), data["seconds"], data["error"]])
            writer.writerow([*fields, row["fixed"], row["broken"], *(row["seconds"][k] for k in STAGES)])


def report(out, records):
    from .final_examples import examples, overview
    summary = summarize_final(records, read_json(out / "manifest.json"))
    write_metrics(out / "metrics.csv", records)
    summary["sha256"] = {k: sha(out / k) for k in ("metrics.csv", "config.json", "scoring-config.json")}
    write_json(out / "summary.json", summary)
    selected = examples(out, records)
    overview(out, summary, selected)
    for mode in MODES:
        group = summary[mode]["all"]
        emit(f'{mode}: {group["matched_cells"]}/{group["reference_cells"]} = '
             f'{percent(group["cell_match"])}, failures {group["failures"]}')
    emit(f'Paired test: {out / "测试结果.html"}')
