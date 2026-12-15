"""Paired character OCR ablation against a frozen run_cell_benchmark output."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from audit_cell_results import paired_interval
from cell_ocr import table_digest
from run_benchmark import ROOT, read_json, sha, write_json
from run_cell_benchmark import _grid, _layout
from tatr_ocr.benchmark import METRICS, check_config, ground_truth
from tatr_ocr.character_fusion import refine
from tatr_ocr.character_marks import point_candidates
from tatr_ocr.export import html_document, table_csv, write_csv
from third_party.tatr import grits

ARMS = ("baseline", "guard", "greedy", "beam")


def edit_distance(a, b):
    """Character edits within one cell, with no whitespace or case folding."""
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    a, b = a[start:], b[start:]
    while a and b and a[-1] == b[-1]:
        a, b = a[:-1], b[:-1]
    if len(a) > len(b):
        a, b = b, a
    if not a:
        return len(b)
    costs = list(range(len(a)+1))
    for i, y in enumerate(b):
        previous, costs = costs, [i+1]
        for j, x in enumerate(a):
            costs.append(min(costs[j]+1, previous[j+1]+1, previous[j]+(x != y)))
    return costs[-1]


def compare_cells(truth, tables):
    def span(c):
        return tuple(sorted(c["row_nums"])), tuple(sorted(c["column_nums"]))
    target = {span(c): c["cell_text"] for c in truth}
    base = tables["baseline"]["cells"]
    if len(truth) != len(base) or len(target) != len(base) or set(target) != set(map(span, base)):
        return None
    counts = Counter()
    for i, c in enumerate(base):
        old, expected = c["text"], target[span(c)]
        previous = edit_distance(old, expected) if old != expected else 0
        counts["edits_before"] += previous
        for arm in ARMS[1:]:
            cell = tables[arm]["cells"][i]
            new = cell["text"]
            if arm == "beam":
                counts["edits_after"] += previous if new == old else edit_distance(new, expected)
            if old == new:
                continue
            event = "fixed" if new == expected else "broken" if old == expected else "still_wrong"
            counts[arm + "_" + event] += 1
            if arm == "beam":
                counts[cell["character_review"]["reason"] + "/" + event] += 1
    return dict(counts)


def evaluate(job):
    sample, cache, baseline, candidates, results, word_hash = job
    name = sample["id"]
    filename = name + ".json"
    dest = results / "records" / filename
    output = results / "combined"
    inputs = [baseline / "combined" / filename, candidates / filename, cache / "words" / filename,
              Path(sample["xml"]), Path(sample["image"]), baseline / "records" / filename]
    hashes = list(map(sha, inputs))
    check_config(hashes[2:5], [word_hash, sample["xml_sha256"], sample["image_sha256"]])
    if dest.exists():
        record = read_json(dest)
        check_config(record["input_sha256"], hashes)
        return record
    previous, local = map(read_json, inputs[:2])
    base = previous["table"]
    check_config([previous["id"], local["id"], local["table_sha256"], local["image_sha256"]],
                 [name, name, table_digest(base), hashes[4]])
    start = perf_counter()
    with Image.open(sample["image"]) as raw:
        points = point_candidates(ImageOps.exif_transpose(raw), base["cells"])
    final = refine(base, local["rows"], points)
    overhead = perf_counter() - start
    tables = {"baseline": base, "beam": final}
    for arm in ("guard", "greedy"):
        tables[arm] = refine(base, local["rows"], points, mode=arm)

    # Never expose annotations, prior scores or evaluation statistics to inference.
    prior = read_json(inputs[5])
    check_config([prior["id"], prior["index"], prior["input_sha256"][2:]],
                 [name, sample["index"], hashes[2:5]])
    prev = previous["metrics"]
    check_config(prior["scores"]["context"], prev)
    truth, stats = ground_truth(sample["xml"], read_json(inputs[2]))
    target = _grid(truth, "cell_text")
    scores = {}
    by_text = {tuple(c["text"] for c in base["cells"]): prev["grits_con"]}
    for arm in ARMS:
        table = tables[arm]
        check_config(_layout(table), _layout(base))
        values = tuple(c["text"] for c in table["cells"])
        grid = _grid(table["cells"], "text")
        if values not in by_text:
            by_text[values] = float(grits.grits_con(target, grid)[0])
        con = by_text[values]
        check_config(int(con == 1.), int(np.array_equal(target, grid)))
        scores[arm] = dict(prev, grits_con=con, acc_con=int(con == 1.))
    check_config(scores["baseline"], prev)
    record = {"id": name, "index": sample["index"], "input_sha256": hashes,
              "category": "complex" if stats["num_spanning_cells"] else "simple",
              "scores": scores, "seconds": local["seconds"] + overhead,
              "changed": {a: tables[a]["character_ocr"]["changed"] for a in ARMS[1:]},
              "audit": final["character_ocr"], "cell_changes": compare_cells(truth, tables)}
    check_config(record["category"], prior["category"])
    check_config(record["cell_changes"] is None, prior["cell_changes"] is None)
    write_json(output / filename, {"id": name, "table": final, "metrics": scores["beam"]})
    write_csv(output / (name + ".csv"), final)
    (output / (name + ".html")).write_text(html_document(name, final), encoding="utf-8")
    write_json(dest, record)
    return record


def aggregate(records, arm):
    data = [r["scores"][arm] for r in records]
    delta = [d["acc_con"] - r["scores"]["baseline"]["acc_con"]
             for r, d in zip(records, data, strict=True)]
    return {"count": len(data), "exact": sum(d["acc_con"] for d in data),
            "gained": delta.count(1), "lost": delta.count(-1),
            **{k: mean(d[k] for d in data) for k in METRICS}}


def report(records, results, baseline):
    with (baseline / "metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        previous = [r for r in csv.DictReader(f) if r["arm"] == "context"][:len(records)]
    counts, decisions, trend = Counter(), Counter(), Counter()
    transitions, paired = [], []
    for r, old in zip(records, previous, strict=True):
        name = r["id"]
        scores = r["scores"]
        check_config([name, r["index"]], [old["id"], int(old["index"])])
        for metric in METRICS:
            check_config(scores["baseline"][metric], float(old[metric]))
        out = results / "combined" / name
        saved = read_json(out.with_suffix(".json"))
        table = saved["table"]
        check_config([saved["id"], saved["metrics"], table["character_ocr"]], [name, scores["beam"], r["audit"]])
        check_config(out.with_suffix(".csv").read_bytes(), table_csv(table).encode("utf-8-sig"))
        check_config(out.with_suffix(".html").read_text(encoding="utf-8"),
                     html_document(name, table).replace("\r\n", "\n"))
        reasons = Counter(c["character_review"]["reason"] for c in table["cells"] if "character_review" in c)
        check_config(sum(reasons.values()), r["changed"]["beam"])
        decisions.update(reasons)
        counts.update(r["cell_changes"] or {})
        delta = scores["beam"]["grits_con"] - scores["baseline"]["grits_con"]
        trend["improved" if delta > 0 else "declined" if delta < 0 else "unchanged"] += 1
        if scores["beam"]["acc_con"] != scores["baseline"]["acc_con"]:
            transitions.append({"index": r["index"], "id": name, "edits": dict(reasons),
                                "transition": "gained" if delta > 0 else "lost"})
        paired.append({"id": name, "scores": {"baseline": scores["baseline"], "context": scores["beam"]}})
    summary = {"tables": len(records), "decisions": dict(decisions),
               "crops": sum(r["audit"]["crops"] for r in records),
               "changed_tables": sum(r["changed"]["beam"] > 0 for r in records),
               "changed_cells": sum(decisions.values()), "seconds_per_table": mean(r["seconds"] for r in records),
               "comparable_tables": sum(r["cell_changes"] is not None for r in records),
               "cell_changes": dict(counts), "content_similarity": dict(trend)}
    for key in ("all", "simple", "complex", "near"):
        rows = [r for r in records if key == "all" or r["category"] == key or
                (key == "near" and 1 <= (r["cell_changes"] or {}).get("edits_before", 0) <= 3)]
        if rows:
            summary[key] = {arm: aggregate(rows, arm) for arm in ARMS}
    with (results / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "id", "category", "arm", *METRICS, "changed_cells"])
        for r in records:
            for arm in ARMS:
                writer.writerow([r["index"], r["id"], r["category"], arm,
                                 *(r["scores"][arm][k] for k in METRICS), r["changed"].get(arm, 0)])
    interval = paired_interval(paired)
    interval["beam_minus_baseline_95"] = interval.pop("context_minus_baseline_95")
    write_json(results / "summary.json", summary)
    write_json(results / "audit.json", {"verified_tables": len(records), "verified_exports": 3*len(records),
               "previous_metrics_sha256": sha(baseline / "metrics.csv"), "metrics_sha256": sha(results / "metrics.csv"),
               "transitions": transitions, **interval})
    print(summary["all"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "baseline", "candidates", "results"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cache, baseline, candidates, results = args.cache, args.baseline, args.candidates, args.results
    manifest = read_json(cache / "manifest.json")
    old, new = [read_json(folder / "config.json") for folder in (baseline, candidates)]
    samples = manifest["samples"][:old["count"]]
    if (not 1 <= args.workers <= 16 or not samples or len(samples) != old["count"]
            or len({s["id"] for s in samples}) != len(samples) or manifest["count"] != len(manifest["samples"])):
        parser.error("Invalid sample count, workers or manifest")
    for config in (old["local"], new):
        check_config(config["manifest_sha256"], sha(cache / "manifest.json"))
    check_config(new["model_sha256"], old["local"]["model_sha256"])
    for name, digest in new["source_sha256"].items():
        check_config(sha(ROOT / name), digest)
    words = read_json(cache / "words-provenance.json")["files"]
    config = {"split": manifest["split"], "seed": manifest["seed"], "count": len(samples),
              "baseline_config_sha256": sha(baseline / "config.json"), "character": new,
              "arms": list(ARMS), "source_sha256": {p: sha(ROOT / p) for p in
              ("run_character_benchmark.py", "tatr_ocr/character_marks.py", "tatr_ocr/character_fusion.py",
               "tatr_ocr/candidate_fusion.py", "run_cell_benchmark.py", "audit_cell_results.py")}}
    if (results / "config.json").exists():
        check_config(read_json(results / "config.json"), config)
    elif results.exists() and any(results.iterdir()):
        parser.error("Use a separate empty results directory")
    else:
        write_json(results / "config.json", config)
    jobs = [(s, cache, baseline, candidates, results, words[s["id"]]) for s in samples]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(evaluate, jobs):
            records.append(record)
            if len(records) % 25 == 0 or len(records) == len(samples):
                print(f"Checked {len(records)}/{len(samples)}", flush=True)
    check_config([r["id"] for r in records], [s["id"] for s in samples])
    report(records, results, baseline)


if __name__ == "__main__":
    main()
