"""Compare layout-only changes on frozen character OCR, tokens and boxes."""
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
from run_benchmark import ROOT, read_json, sha, write_json
from run_cell_benchmark import _grid, _layout
from run_character_benchmark import aggregate
from tatr_ocr.benchmark import METRICS, check_config, ground_truth
from tatr_ocr.export import html_document, table_csv, write_csv
from tatr_ocr.layout_refinement import refine_layout
from third_party.tatr import grits

ARMS = ("baseline", "split", "spacing", "combined")


def _compact(text):
    return "".join(text.split())


def diagnose(truth, tokens, before, after):
    """Conservative evidence of an error source, not a causal label."""
    def key(c):
        return tuple(sorted(c["row_nums"])), tuple(sorted(c["column_nums"]))

    expected = {key(c): c["cell_text"] for c in truth}
    if (len(expected) != len(truth) or len(before) != len(truth)
            or set(map(key, before)) != set(expected)):
        return "structure", {}
    counts = Counter()
    for old, new in zip(before, after, strict=True):
        target = expected[key(old)]
        a, b = old["text"], new["text"]
        if a != target:
            counts["errors_before"] += 1
            if _compact(a) == _compact(target):
                counts["whitespace"] += 1
                if len(old["token_indices"]) == 1:
                    counts["one_token_whitespace"] += 1
        if b != target:
            counts["errors_after"] += 1
        if a != b:
            outcome = "fixed" if b == target else "broken" if a == target else "still_wrong"
            counts[outcome] += 1
            counts[new["layout_review"]["reason"] + "/" + outcome] += 1
    if not counts["errors_before"]:
        return "exact", dict(counts)
    if counts["whitespace"] == counts["errors_before"]:
        return "whitespace", dict(counts)
    need = Counter(_compact("".join(expected.values())))
    final = Counter(_compact("".join(c["text"] for c in before)))
    if need == final:
        return "redistribution_possible", dict(counts)
    raw = Counter(_compact("".join(t["text"] for t in tokens)))
    # Maximum observed count per character across both sources. Even this
    # optimistic count can fall short because of OCR, detection or annotation.
    return ("character_shortage" if need - (raw | final) else "unresolved"), dict(counts)


def evaluate(job):
    s, cache, ablation, baseline, out = job
    name = s["id"]
    fn = name + ".json"
    paths = [cache / group / fn for group in ("predictions", "ocr", "words")]
    hashes = [sha(p) for p in paths]
    check_config(read_json(ablation / "records" / fn)["input_sha256"], hashes)
    previous, ocr = read_json(baseline / "combined" / fn), read_json(paths[1])
    check_config([previous["id"], ocr["id"], sha(s["image"])], [name, name, s["image_sha256"]])
    base, tokens = previous["table"], ocr["tokens"]
    started = perf_counter()
    with Image.open(s["image"]) as raw:
        image = ImageOps.exif_transpose(raw)
        check_config(list(image.size), ocr["image_size"])
        final = refine_layout(base, tokens, image)
        seconds = perf_counter()-started
        variants = {"baseline": base, "combined": final,
                    "split": refine_layout(base, tokens, image, spacing=False),
                    "spacing": refine_layout(base, tokens, image, split=False)}

    # All variants are fixed before reading evaluation targets.
    prior = read_json(baseline / "records" / fn)
    check_config([name, s["index"], previous["metrics"]], [prior["id"], prior["index"], prior["scores"]["beam"]])
    check_config([hashes[2], sha(s["xml"]), s["image_sha256"]], prior["input_sha256"][2:5])
    truth, _ = ground_truth(s["xml"], read_json(paths[2]))
    target = _grid(truth, "cell_text")
    scores, changed = {}, {}
    memo = {tuple(c["text"] for c in base["cells"]): previous["metrics"]["grits_con"]}
    for arm in ARMS:
        table = variants[arm]
        check_config(_layout(table), _layout(base))
        text = tuple(c["text"] for c in table["cells"])
        grid = _grid(table["cells"], "text")
        if text not in memo:
            memo[text] = float(grits.grits_con(target, grid)[0])
        check_config(int(memo[text] == 1.), int(np.array_equal(target, grid)))
        scores[arm] = dict(previous["metrics"], grits_con=memo[text], acc_con=int(memo[text] == 1.))
        changed[arm] = sum(a != c["text"] for a, c in zip(text, base["cells"], strict=True))
    check_config(scores["baseline"], previous["metrics"])
    diagnosis, changes = diagnose(truth, tokens, base["cells"], final["cells"])
    check_config(diagnosis == "structure", prior["cell_changes"] is None)
    check_config(final["layout_refinement"]["changed"], changed["combined"])
    folder = out / "combined"
    write_json(folder / fn, {"id": name, "table": final, "metrics": scores["combined"]})
    write_csv(folder / (name + ".csv"), final)
    (folder / (name + ".html")).write_text(html_document(name, final), encoding="utf-8")
    record = {"id": name, "index": s["index"], "category": prior["category"], "scores": scores,
              "changed": changed, "diagnosis": diagnosis, "cell_changes": changes, "seconds": seconds,
              "audit": final["layout_refinement"], "input_sha256": hashes + [sha(baseline / "combined" / fn)]}
    write_json(out / "records" / fn, record)
    return record


def report(records, out, baseline):
    with (baseline / "metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        previous = [r for r in csv.DictReader(f) if r["arm"] == "beam"]
    counts, decisions, trend = Counter(), Counter(), Counter()
    transitions, paired = [], []
    with (out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "id", "category", "arm", *METRICS, "changed_cells", "diagnosis_before"])
        for r, old in zip(records, previous, strict=True):
            name, scores = r["id"], r["scores"]
            check_config([name, r["index"]], [old["id"], int(old["index"])])
            for metric in METRICS:
                check_config(scores["baseline"][metric], float(old[metric]))
            for arm in ARMS:
                writer.writerow([r["index"], name, r["category"], arm, *(scores[arm][m] for m in METRICS),
                                 r["changed"][arm], r["diagnosis"]])
            path = out / "combined" / name
            saved = read_json(path.with_suffix(".json"))
            table = saved["table"]
            check_config([saved["id"], saved["metrics"], table["layout_refinement"]],
                         [name, scores["combined"], r["audit"]])
            check_config(path.with_suffix(".csv").read_bytes(), table_csv(table).encode("utf-8-sig"))
            check_config(path.with_suffix(".html").read_text(encoding="utf-8"),
                         html_document(name, table).replace("\r\n", "\n"))
            counts.update(r["cell_changes"])
            decisions.update(r["audit"]["decisions"])
            a, b = scores["baseline"], scores["combined"]
            trend["improved" if b["grits_con"] > a["grits_con"] else
                  "declined" if b["grits_con"] < a["grits_con"] else "unchanged"] += 1
            if a["acc_con"] != b["acc_con"]:
                transitions.append({"index": r["index"], "id": name, "edits": r["audit"]["decisions"],
                                    "transition": "gained" if b["acc_con"] else "lost"})
            paired.append({"id": name, "scores": {"baseline": a, "context": b}})
    ci = paired_interval(paired)
    ci["combined_minus_baseline_95"] = ci.pop("context_minus_baseline_95")
    summary = {"all": {arm: aggregate(records, arm) for arm in ARMS},
               "diagnosis_before": dict(Counter(r["diagnosis"] for r in records)),
               "content_similarity": dict(trend), "cell_changes": dict(counts), "decisions": dict(decisions),
               "changed_tables": sum(r["changed"]["combined"] > 0 for r in records),
               "seconds_per_table": mean(r["seconds"] for r in records)}
    write_json(out / "summary.json", summary)
    write_json(out / "audit.json", {"verified_tables": len(records), "verified_exports": 3*len(records),
               "transitions": transitions, "metrics_sha256": sha(out / "metrics.csv"),
               "previous_metrics_sha256": sha(baseline / "metrics.csv"), **ci})
    print(summary["all"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "ablation", "baseline", "results"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.results
    if not 1 <= args.workers <= 16 or (out.exists() and any(out.iterdir())):
        parser.error("Use 1-16 workers and a fresh output directory")
    manifest = args.cache / "manifest.json"
    config = read_json(args.baseline / "config.json")
    check_config(config["character"]["manifest_sha256"], sha(manifest))
    check_config(read_json(args.ablation / "config.json")["manifest_sha256"], sha(manifest))
    samples = read_json(manifest)["samples"][:config["count"]]
    check_config(len({s["id"] for s in samples}), config["count"])
    sources = ("run_layout_benchmark.py", "tatr_ocr/layout_refinement.py", "tatr_ocr/text_processing.py",
               "tatr_ocr/cell_crop.py", "tatr_ocr/context_consistency.py",
               "tatr_ocr/column_split.py", "tatr_ocr/candidate_fusion.py")
    write_json(out / "config.json", {"count": len(samples), "split": config["split"], "seed": config["seed"],
               "arms": list(ARMS), "manifest_sha256": sha(manifest),
               "baseline_config_sha256": sha(args.baseline / "config.json"),
               "source_sha256": {k: sha(ROOT / k) for k in sources}})
    jobs = [(s, args.cache, args.ablation, args.baseline, out) for s in samples]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(evaluate, jobs):
            records.append(result)
            if len(records) % 50 == 0 or len(records) == len(samples):
                print(f"Verified {len(records)}/{len(samples)}", flush=True)
    report(records, out, args.baseline)


if __name__ == "__main__":
    main()
