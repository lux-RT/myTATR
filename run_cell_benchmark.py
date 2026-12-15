"""Paired, resumable evaluation of cached cell OCR. Never feed labels to fusion."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from statistics import mean
from time import monotonic, perf_counter, sleep

import numpy as np

from cell_ocr import table_digest
from run_benchmark import ROOT, read_json, sha, write_json
from tatr_ocr.benchmark import check_config, ground_truth
from tatr_ocr.candidate_fusion import combine
from tatr_ocr.export import html_document, write_csv
from third_party.tatr import grits

POLICIES = ("baseline", "confidence", "context")


def _grid(cells, key):
    return np.array(grits.cells_to_grid(cells, key), dtype=object)


def _layout(table):
    return [(c["row_nums"], c["column_nums"], c["bbox"]) for c in table["cells"]]


def cell_changes(truth, before, after):
    def span(cell):
        return tuple(sorted(cell["row_nums"])), tuple(sorted(cell["column_nums"]))
    expected = {span(c): c["cell_text"] for c in truth}
    if (len(expected) != len(truth) or len(truth) != len(before)
            or set(expected) != set(map(span, before))):
        return None
    counts = Counter()
    for a, b in zip(before, after, strict=True):
        if a["text"] == b["text"]:
            continue
        target = expected[span(a)]
        event = "fixed" if b["text"] == target else "broken" if a["text"] == target else "still_wrong"
        counts[event] += 1
        counts[b["second_pass"]["reason"] + "_" + event] += 1
    return dict(counts)


def evaluate(job):
    sample, cache, baseline, candidates, results, word_hash = job
    name = sample["id"]
    filename = name + ".json"
    dest = results / "records" / filename
    output = results / "combined"
    inputs = [baseline / "combined" / filename, candidates / filename,
              cache / "words" / filename, Path(sample["xml"]), Path(sample["image"])]
    hashes = list(map(sha, inputs))
    check_config(hashes[2:], [word_hash, sample["xml_sha256"], sample["image_sha256"]])
    if dest.exists():
        record = read_json(dest)
        check_config(record["input_sha256"], hashes)
        if all((output / (name + ext)).is_file() for ext in (".json", ".csv", ".html")):
            return record
    previous, local = map(read_json, inputs[:2])
    base = previous["table"]
    check_config([previous["id"], local["id"], local["table_sha256"], local["image_sha256"]],
                 [name, name, table_digest(base), hashes[4]])
    start = perf_counter()
    fused = combine(base, local["candidates"])
    overhead = perf_counter() - start
    confidence = combine(base, local["candidates"], policy="confidence")
    # Only after all predictions have been produced, reconstruct the reference.
    truth, stats = ground_truth(sample["xml"], read_json(inputs[2]))
    target = _grid(truth, "cell_text")
    original = _grid(base["cells"], "text")
    prev = previous["metrics"]
    check_config(int(np.array_equal(target, original)), prev["acc_con"])
    scores = {}
    for arm, table in zip(POLICIES, (base, confidence, fused), strict=True):
        check_config(_layout(table), _layout(base))
        grid = _grid(table["cells"], "text")
        # Unchanged content uses the archived official score. Structure and
        # location have identical inputs for all three arms, checked above.
        con = prev["grits_con"] if np.array_equal(grid, original) else float(grits.grits_con(target, grid)[0])
        scores[arm] = dict(prev, grits_con=con, acc_con=int(con == 1))
        check_config(scores[arm]["acc_con"], int(np.array_equal(grid, target)))
    record = {"id": name, "index": sample["index"], "input_sha256": hashes,
              "category": "complex" if stats["num_spanning_cells"] else "simple",
              "scores": scores, "seconds": local["seconds"] + overhead,
              "lines": sum(len(row["lines"]) for row in local["candidates"]),
              "audit": fused["cell_ocr"], "confidence_changes": confidence["cell_ocr"]["changed"],
              "cell_changes": cell_changes(truth, base["cells"], fused["cells"])}
    write_json(output / filename, {"id": name, "table": fused, "metrics": scores["context"]})
    write_csv(output / (name + ".csv"), fused)
    (output / (name + ".html")).write_text(html_document(name, fused), encoding="utf-8")
    write_json(dest, record)
    return record


def report(records, results):
    def aggregate(rows, arm):
        data = [r["scores"][arm] for r in rows]
        delta = [d["acc_con"] - r["scores"]["baseline"]["acc_con"]
                 for r, d in zip(rows, data, strict=True)]
        return {"count": len(data), "exact": sum(d["acc_con"] for d in data),
                "gained": delta.count(1), "lost": delta.count(-1),
                **{k: mean(d[k] for d in data) for k in data[0]}}
    totals = Counter()
    decisions = Counter()
    for r in records:
        totals.update(r["cell_changes"] or {})
        decisions.update(r["audit"]["decisions"])
    summary = {"tables": len(records), "lines": sum(r["lines"] for r in records),
               "reviewed": sum(r["audit"]["reviewed"] for r in records),
               "changed": sum(r["audit"]["changed"] for r in records),
               "changed_tables": sum(r["audit"]["changed"] > 0 for r in records),
               "seconds_per_table": mean(r["seconds"] for r in records),
               "comparable_tables": sum(r["cell_changes"] is not None for r in records),
               "cell_changes": dict(totals), "decisions": dict(decisions)}
    for key in ("all", "simple", "complex"):
        rows = [r for r in records if key == "all" or r["category"] == key]
        if rows:
            summary[key] = {arm: aggregate(rows, arm) for arm in POLICIES}
    with (results / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "id", "category", "arm", "acc_con", "grits_con", "grits_top",
                         "grits_loc", "changed_cells"])
        for r in records:
            for arm, changed in zip(POLICIES, (0, r["confidence_changes"], r["audit"]["changed"]), strict=True):
                d = r["scores"][arm]
                writer.writerow([r["index"], r["id"], r["category"], arm, d["acc_con"],
                                 d["grits_con"], d["grits_top"], d["grits_loc"], changed])
    write_json(results / "summary.json", summary)
    print(summary["all"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "baseline", "candidates", "results"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--count", type=int, help="Use a fixed prefix of the full manifest")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    cache, baseline, candidates, results = args.cache, args.baseline, args.candidates, args.results
    manifest = read_json(cache / "manifest.json")
    samples = manifest["samples"]
    count = len(samples) if args.count is None else args.count
    if (not 1 <= count <= len(samples) or not 1 <= args.workers <= 16
            or len({s["id"] for s in samples}) != len(samples) or manifest["count"] != len(samples)):
        parser.error("Invalid sample count, workers or manifest")
    samples = samples[:count]
    stamp = sha(cache / "manifest.json")
    old, new = [read_json(folder / "config.json") for folder in (baseline, candidates)]
    check_config(old["manifest_sha256"], stamp)
    check_config(new["manifest_sha256"], stamp)
    check_config(new["model_sha256"], old["ocr"]["models"][new["model"]])
    check_config(new["worker_sha256"], sha(ROOT / "cell_ocr.py"))
    check_config(new["crop_sha256"], sha(ROOT / "tatr_ocr/cell_crop.py"))
    check_config(old["words_sha256"], sha(cache / "words-provenance.json"))
    words = read_json(cache / "words-provenance.json")["files"]
    config = {"split": manifest["split"], "seed": manifest["seed"], "count": count,
              "baseline_config_sha256": sha(baseline / "config.json"), "local": new,
              "policies": list(POLICIES), "source_sha256": {p: sha(ROOT / p) for p in
              ("run_cell_benchmark.py", "tatr_ocr/context_consistency.py", "tatr_ocr/candidate_fusion.py")}}
    if (results / "config.json").exists():
        check_config(read_json(results / "config.json"), config)
    elif results.exists() and any(results.iterdir()):
        parser.error("Use a separate empty results directory")
    else:
        write_json(results / "config.json", config)
    deadline = monotonic() + args.wait_seconds
    todo = samples.copy()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while todo:
            ready = [s for s in todo if (candidates / (s["id"] + ".json")).is_file()]
            if not ready:
                if monotonic() >= deadline:
                    raise FileNotFoundError("Missing cell OCR for " + todo[0]["id"])
                sleep(3)
                continue
            jobs = [(s, cache, baseline, candidates, results, words[s["id"]]) for s in ready]
            for record in pool.map(evaluate, jobs):
                records.append(record)
                if len(records) % 25 == 0 or len(records) == count:
                    print(f"Scored {len(records)}/{count}", flush=True)
            done = {s["id"] for s in ready}
            todo = [s for s in todo if s["id"] not in done]
    records.sort(key=lambda r: r["index"])
    check_config([r["id"] for r in records], [s["id"] for s in samples])
    report(records, results)


if __name__ == "__main__":
    main()
