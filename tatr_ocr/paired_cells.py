"""Paired micro-averages with whole-article resampling for the nine interventions."""
from collections import Counter, defaultdict
import csv
from statistics import mean

import numpy as np

from run_benchmark import emit, sha, write_json
from .benchmark import METRICS
from .cell_metrics import aggregate_cells, percent


INTERVENTIONS = {
    "boundary": "边界修正", "text": "文字拼接", "assignment": "文字归属",
    "conflict": "合并冲突修复", "local": "局部 OCR 候选来源", "context": "上下文融合",
    "beam": "字符多候选", "enhancement": "双尺度图像增强", "protection": "上轮改写复查",
}
STAGES = ("original", "s1", "s2", "s3", "s4", "s5", "s6", "greedy_plain", "s7", "s8", "nine", "layout")
PAIRS = ([(key, "no_" + key, "nine") for key in INTERVENTIONS]
         + [("add_" + b, a, b) for a, b in zip(STAGES, STAGES[1:])]
         + [("nine_total", "original", "nine"), ("latest_total", "original", "layout")])
REPLICATES = 20000
SEED = 42


def paired_intervals(records, pairs, replicates=REPLICATES):
    """Bootstrap ratios of totals. All comparisons share each draw of source papers."""
    groups = defaultdict(lambda: np.zeros(len(pairs)+1, dtype=np.int64))
    for r in records:
        scores = r["scores"]
        denom = {s["reference_cells"] for s in scores.values()}
        if len(denom) != 1:
            raise ValueError("All arms must use the same nonempty reference cells")
        row = groups[r["id"].split("_table_")[0]]
        row[0] += denom.pop()
        for i, (_, a, b) in enumerate(pairs, 1):
            row[i] += scores[b]["matched_cells"] - scores[a]["matched_cells"]
    if not groups:
        raise ValueError("Empty paired comparison")
    counts = np.stack(list(groups.values()))
    rng = np.random.default_rng(SEED)
    blocks = []
    n = len(groups)
    for start in range(0, replicates, 256):
        size = min(256, replicates-start)
        indices = rng.integers(n, size=(size, n))
        indices += np.arange(size)[:, None]*n
        weights = np.bincount(indices.ravel(), minlength=size*n).reshape(size, n)
        totals = weights @ counts
        totals = totals[totals[:, 0] > 0]
        blocks.append(100*totals[:, 1:]/totals[:, :1])
    deltas = np.concatenate(blocks)
    if not len(deltas):
        raise ValueError("No nonempty reference cells")
    interval = {}
    for j, (name, _, _) in enumerate(pairs):
        interval[name] = {"ci95_pp": np.quantile(deltas[:, j], [.025, .975]).tolist()}
        if name in INTERVENTIONS:
            # Nine primary contrasts. Secondary forward steps are descriptive.
            tail = .025 / len(INTERVENTIONS)
            interval[name]["bonferroni_pp"] = np.quantile(deltas[:, j], [tail, 1-tail]).tolist()
    return interval


def summarize(records, manifest):
    ids = [s["id"] for s in manifest["samples"]]
    if (len(ids) != manifest["count"] or len(set(ids)) != len(ids)
            or [r["id"] for r in records] != ids
            or [r["index"] for r in records] != list(range(1, len(ids)+1))):
        raise ValueError("Each manifest table must occur exactly once in the original order")
    arms = [*STAGES, *("no_" + k for k in INTERVENTIONS)]
    for r in records:
        if set(r["scores"]) != set(arms):
            raise ValueError(f"Incomplete controls for {r['id']}")
        for label, a, b in PAIRS:
            change = r["changes"][label]
            delta = r["scores"][b]["matched_cells"] - r["scores"][a]["matched_cells"]
            if change["fixed"] - change["broken"] != delta:
                raise ValueError(f"Changed-cell counts disagree for {r['id']} {label}")
    totals = {k: aggregate_cells([r["scores"][k] for r in records]) for k in arms}
    intervals = paired_intervals(records, PAIRS)
    comparisons = {}
    for name, a, b in PAIRS:
        old, new = totals[a], totals[b]
        change = new["matched_cells"]-old["matched_cells"]
        comparisons[name] = {
            "before": a, "after": b, "net": change,
            "fixed": sum(r["changes"][name]["fixed"] for r in records),
            "broken": sum(r["changes"][name]["broken"] for r in records),
            "delta_pp": 100*change/old["reference_cells"],
            "relative_pct": 100*change/old["matched_cells"] if old["matched_cells"] else None,
            **intervals[name],
        }
    counts = Counter()
    for r in records:
        counts.update(r["ocr_counts"])
    return {"tables": len(ids), "articles": len({s.split("_table_")[0] for s in ids}),
            "seed": manifest["seed"], "split": manifest["split"],
            "bootstrap": {"unit": "article", "replicates": REPLICATES, "seed": SEED,
                          "family_size": len(INTERVENTIONS)},
            "arms": totals, "comparisons": comparisons, "ocr_counts": dict(counts),
            "official": {k: {m: mean(r["official"][k][m] for r in records) for m in METRICS}
                         for k in ("original", "nine", "layout")}}


def report(work, records, manifest):
    summary = summarize(records, manifest)
    totals = summary["arms"]
    with (work / "tables.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "id", "category", "reference_cells",
                         *(k + "_" + m for k in totals for m in ("matched", "predicted")),
                         *(k + "_" + m for k in summary["official"] for m in METRICS)])
        for r in records:
            writer.writerow([r["index"], r["id"], r["category"], r["scores"]["nine"]["reference_cells"],
                             *(r["scores"][k][m] for k in totals for m in ("matched_cells", "predicted_cells")),
                             *(r["official"][k][m] for k in summary["official"] for m in METRICS)])
    with (work / "comparisons.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["contrast", "before", "after", "before_match", "after_match", "fixed", "broken",
                         "net", "delta_pp", "relative_pct", "lower95_pp", "upper95_pp",
                         "bonferroni_lower_pp", "bonferroni_upper_pp"])
        for label, a, b in PAIRS:
            d = summary["comparisons"][label]
            writer.writerow([label, a, b, totals[a]["cell_match"], totals[b]["cell_match"],
                             d["fixed"], d["broken"], d["net"], d["delta_pp"], d["relative_pct"],
                             *d["ci95_pp"], *d.get("bonferroni_pp", (None, None))])
    summary["sha256"] = {f: sha(work / f) for f in (
        "tables.csv", "comparisons.csv", "scoring-config.json", "inputs-config.json")}
    write_json(work / "summary.json", summary)
    rows = []
    for n, (key, title) in enumerate(INTERVENTIONS.items(), 1):
        d = summary["comparisons"][key]
        low, high = d["bonferroni_pp"]
        rows.append(f'<tr><td>{n}. {title}</td><td>{percent(totals[d["before"]]["cell_match"])}</td>'
                    f'<td>{d["fixed"]}</td><td>{d["broken"]}</td><td>{d["net"]:+d}</td>'
                    f'<td>{d["delta_pp"]:+.3f}</td><td>[{low:+.3f}, {high:+.3f}]</td></tr>')
    path = work / "测试结果.html"
    path.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>非空单元格消融实验</title><style>body{{max-width:1060px;margin:48px auto;color:#18364a;
font:16px/1.8 system-ui}}table{{border-collapse:collapse;width:100%}}td,th{{padding:8px;
border:1px solid #bac7d1;text-align:right}}th{{background:#edf4f8}}td:first-child{{text-align:left}}</style>
<h1>非空单元格完全匹配率</h1><p>{summary["tables"]} 张图，{summary["articles"]} 篇论文，
{totals["nine"]["reference_cells"]:,} 个非空标注格。行、列跨度和原文必须完全一致。</p>
<h2>原版 {percent(totals["original"]["cell_match"])} → 九项全开 {percent(totals["nine"]["cell_match"])}
 → 加版面修正 {percent(totals["layout"]["cell_match"])}</h2>
<p>每次只关闭一项。贡献为九项全开减去关闭该项的结果，正值表示开启该项有利。各项贡献不可相加。</p>
<table><tr><th>关闭项</th><th>关闭后</th><th>开启修对</th><th>开启改错</th><th>净增</th>
<th>贡献（百分点）</th><th>校正区间（百分点）</th></tr>{''.join(rows)}</table>
<p>按论文配对重采样 {REPLICATES:,} 次，九项比较采用 Bonferroni 校正，整体置信水平为 95%。
移除局部候选后，依赖这些候选的规则也失去输入。第六项关闭时仍按置信度选择。</p>
<a href="tables.csv">逐表统计</a> · <a href="comparisons.csv">逐项及累计对照</a> ·
<a href="summary.json">完整统计</a></html>""", encoding="utf-8")
    for k in ("original", "nine", "layout"):
        t = totals[k]
        emit(f'{k}: {t["matched_cells"]}/{t["reference_cells"]} = {percent(t["cell_match"])}')
    emit(f"Report: {path}")
