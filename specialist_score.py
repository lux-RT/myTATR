"""Score locked image-only outputs against the previous complete pipeline on the same 1,000 papers."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path

import numpy as np

from enhance_stages import checked
from enhancement_report import compare, uncertainty
from preprocess_ocr import validation, MANIFEST
from run_benchmark import ROOT, WORDS_SHA256, read_json, sha, write_json
from score_enhanced_table import differences, span, body
from specialist_predict import receipts
from table_readout import check
from tatr_ocr.benchmark import ground_truth
from tatr_ocr.preprocessing_metrics import raw_metrics, hit_counts, compact, group_by_reference
from tatr_ocr.table_diagnostics import diagnose
from third_party.tatr import grits

BASE = ROOT/"docs/table-ocr-enhancement"
PUBLIC = ROOT/"docs/table-specialist"
TEXT = {"id", "category", "ocr_kind", "result_kind", "actions"}


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{k: v if k in TEXT else int(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def grid_exact(gold, predicted):
    target = grits.cells_to_grid(gold, "cell_text")
    actual = grits.cells_to_grid(predicted, "text")
    score = grits.grits_con(np.asarray(target, dtype=object), np.asarray(actual, dtype=object))[0]
    check((score == 1.) == (target == actual), "Content evaluation mismatch")
    return int(score == 1.)


def coverage(truth, readings, decisions):
    """Post-hoc candidate coverage. This function never emits text or changes a prediction."""
    targets = sorted(truth, key=span)
    order = list(map(span, targets))
    expected = [cell["cell_text"] for cell in targets]
    candidates = [group_by_reference(targets, tokens) for tokens in readings]
    raw = sum(compact(s) not in col for s, col in zip(expected, zip(*candidates), strict=True))
    stages = [sorted(cells, key=span) for cells in decisions]
    check(all(list(map(span, stage)) == list(map(span, stages[0])) for stage in stages), "Grid changed")
    layout = list(map(span, stages[0])) == order
    all_final, any_body = True, True
    if layout:
        for i, target in enumerate(expected):
            exact_pool = [stage[i]["text"] for stage in stages]
            all_final &= target in exact_pool
            plain = [compact(t) for t in exact_pool] + [stage[i] for stage in candidates]
            any_body &= any(body(compact(target)) == body(t) for t in plain)
    return dict(ocr_pool=int(not raw), no_candidate=raw, content_pool=int(layout and all_final),
                body_pool=int(layout and any_body))


def score(task, *, base, medium, cache, out):
    sample, hashes, expected, word_hash = task
    name = sample["id"]
    fn = name+".json"
    check(sha(sample["image"]) == sample["image_sha256"] and sha(sample["xml"]) == sample["xml_sha256"], name)
    check(sha(medium/"medium"/fn) == hashes["medium"], name)
    data = checked(out, "resolved", name, hashes["resolved"])
    final = checked(out, "result", name, hashes["result"])
    check(data["parents"] == {k: hashes[k] for k in ("structure", "enhanced", "medium")}, name)
    check(final["parents"] == {k: hashes[k] for k in ("structure", "assigned", "final", "resolved")}, name)
    old = checked(base, "enhanced", name, hashes["enhanced"])
    previous = checked(base, "final", name, hashes["final"])["table"]["cells"]
    check(all(obj["image_sha256"] == sample["image_sha256"] for obj in (old, data, final)), name)
    words = cache/"words"/fn
    check(sha(words) == word_hash, name)
    truth, stats = ground_truth(sample["xml"], read_json(words))
    tokens = data["tokens"]
    cells = final["table"]["cells"]
    first = raw_metrics(truth, tokens)
    broad = checked(medium, "medium", name, hashes["medium"])
    assigned = checked(base, "assigned", name, hashes["assigned"])["table"]["cells"]
    initial = checked(base, "readout", name, hashes["readout"])
    pool = coverage(truth, [initial["tokens"], old["tokens"], broad["tokens"], tokens],
                    [assigned, previous, cells])
    detail, cases = differences(truth, old["tokens"], tokens, cells)
    paired = hit_counts(truth, cells, previous)
    exact = grid_exact(truth, cells)
    check(raw_metrics(truth, old["tokens"])["ocr_exact"] == expected["ocr_exact"], name)
    check(expected["matched_cells"] == paired["matched_cells"]-paired["fixed"]+paired["broken"], name)
    check(expected["acc_con"] == int(grits.cells_to_grid(previous, "text") ==
                                    grits.cells_to_grid(truth, "cell_text")), name)
    row = dict(index=sample["index"], id=name, category="complex" if stats["num_spanning_cells"] else "simple",
               raw_exact=expected["ocr_exact"], raw_cells=expected["ocr_exact_cells"],
               previous_exact=expected["acc_con"], previous_matched=expected["matched_cells"],
               acc_con=exact, **first, **detail, **paired, **diagnose(truth, cells, exact), **pool,
               changed=len(data["changes"]), changed_cells=len(final["changes"]),
               paired_boxes=data["matches"], glyph_count=data["classified"],
               actions=json.dumps(data["counts"], sort_keys=True, separators=(",", ":")))
    write_json(out/"audit"/fn, dict(id=name, differences=cases, source=hashes))
    return row


def summarize(rows):
    original = records(BASE/"metrics.csv")
    check(len(rows) == len(original) == 1000, "Missing rows")
    check(len({r["id"].split("_table_")[0] for r in rows}) == 1000, "Duplicate paper")
    for r, old in zip(rows, original):
        for k, field in (("id", "id"), ("index", "index"), ("reference_cells", "reference_cells"),
                         ("raw_exact", "ocr_exact"), ("previous_exact", "acc_con"),
                         ("previous_matched", "matched_cells"), ("raw_cells", "ocr_exact_cells")):
            check(r[k] == old[field], k)
        check(r["ocr_exact"] == int(r["ocr_wrong"] == 0) == int(r["ocr_kind"] == "exact"), r["id"])
        check(r["acc_con"] == int(r["result_kind"] == "exact"), r["id"])
        check(max(r["raw_exact"], r["ocr_exact"]) <= r["ocr_pool"] == int(r["no_candidate"] == 0), r["id"])
        check(r["strict_table"] <= r["content_pool"] <= r["body_pool"] <= r["same_layout"], r["id"])
        check(0 <= r["matched_cells"] <= r["reference_cells"], r["id"])
        check(r["matched_cells"]-r["previous_matched"] == r["fixed"]-r["broken"], r["id"])
        check(r["ocr_exact_cells"]-r["raw_cells"] == r["ocr_fixed"]-r["ocr_broken"], r["id"])
    counts = Counter()
    for r in rows:
        counts.update(json.loads(r["actions"]))
    summary = dict(tables=len(rows), ocr=compare(rows, "raw_exact", "ocr_exact"),
                   table=compare(rows, "previous_exact", "acc_con"), paired=uncertainty(rows),
                   passage=compare(rows, "ocr_exact", "acc_con"), actions=dict(counts),
                   ocr_kinds=dict(Counter(r["ocr_kind"] for r in rows)),
                   final_kinds=dict(Counter(r["result_kind"] for r in rows)),
                   lost_after_ocr=dict(Counter(r["result_kind"] for r in rows if r["ocr_exact"] and not r["acc_con"])),
                   changed_tables=sum(bool(r["changed"]) for r in rows),
                   ocr_one_cell=sum(r["ocr_wrong"] == 1 for r in rows),
                   improved_tables=sum(r["matched_cells"] > r["previous_matched"] for r in rows),
                   worse_tables=sum(r["matched_cells"] < r["previous_matched"] for r in rows))
    for key in ("matched_cells", "reference_cells", "previous_matched", "fixed", "broken", "raw_cells",
                "ocr_exact_cells", "ocr_fixed", "ocr_broken", "same_layout", "strict_table", "ocr_one_edit",
                "final_one_edit", "one_cell_off", "one_symbol_short", "changed", "changed_cells",
                "paired_boxes", "glyph_count", "symbol_missing", "symbol_extra", "symbol_count",
                "ocr_pool", "no_candidate", "content_pool", "body_pool"):
        summary[key] = sum(r[key] for r in rows)
    return summary


def verify(folder):
    cfg = read_json(folder/"config.json")
    check(sha(folder/"metrics.csv") == cfg["metrics"] and sha(BASE/"metrics.csv") == cfg["baseline"], "CSV drift")
    check(sha(MANIFEST) == cfg["validation_manifest"], "Changed sample list")
    for name, digest in cfg["scripts"].items():
        check(sha(ROOT/name) == digest, name)
    for k, digest in cfg["model"].items():
        check(sha(ROOT/"specialist_model"/k) == digest, k)
    summary = summarize(records(folder/"metrics.csv"))
    check(summary == read_json(folder/"summary.json"), "Summary mismatch")
    return summary


def run(args):
    config = read_json(args.out/"specialist.json")
    tasks = receipts(args.base, args.medium, args.out, args.model)
    phases = {k: read_json(args.out/(k+".json")) for k in ("resolved", "result")}
    phases["readout"] = read_json(args.base/"readout.json")
    samples = validation(args.cache)
    ids = {s["id"] for s in samples}
    check(all(set(s) == ids for s in phases.values()), "Incomplete predictions")
    prev = records(BASE/"metrics.csv")
    check(sha(BASE/"metrics.csv") == read_json(BASE/"config.json")["artifacts"]["metrics.csv"], "Baseline drift")
    provenance = read_json(args.cache/"words-provenance.json")
    check(provenance["archive_sha256"] == WORDS_SHA256 and ids == set(provenance["files"]), "Changed answers")
    jobs = []
    for (image, hashes), sample, old in zip(tasks, samples, prev, strict=True):
        name = sample["id"]
        check(name == image["id"] == old["id"] and image["image_sha256"] == sample["image_sha256"], name)
        hashes.update({k: items[name] for k, items in phases.items()})
        jobs.append((sample, hashes, old, provenance["files"][name]))
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        fn = partial(score, base=args.base, medium=args.medium, cache=args.cache, out=args.out)
        for i, row in enumerate(pool.map(fn, jobs), 1):
            rows.append(row)
            if i % 100 == 0 or i == 1:
                print("Scored", i, flush=True)
    summary = summarize(rows)
    args.report.mkdir(parents=True, exist_ok=True)
    table = args.report/"metrics.csv"
    with table.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    config["scripts"]["specialist_score.py"] = sha(__file__)
    config.update(metrics=sha(table), baseline=sha(BASE/"metrics.csv"), validation_manifest=sha(MANIFEST),
                  results={k: sha((args.base if k == "readout" else args.out)/(k+".json")) for k in phases})
    write_json(args.report/"config.json", config)
    write_json(args.report/"summary.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--model", type=Path, default=ROOT/"specialist_model")
    p.add_argument("--report", type=Path, default=PUBLIC)
    for key in ("base", "medium", "cache", "out"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if not args.verify and not all((args.base, args.medium, args.cache, args.out)):
        p.error("Scoring requires --base, --medium, --cache and --out")
    print(json.dumps(verify(args.report) if args.verify else run(args), ensure_ascii=False, indent=2))
