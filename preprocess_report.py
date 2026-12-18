"""Audit every outcome and export path-free paired results for the OCR experiment."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from preprocess_ocr import ARMS, BASE, MANIFEST
from run_benchmark import read_json, sha, write_json
from tatr_ocr.preprocessing_metrics import hit_counts, raw_metrics
from tatr_ocr.table_diagnostics import diagnose


STAGE_COUNTS = ("reference_cells", "matched_cells", "acc_con", "fixed", "broken",
          "ocr_exact", "ocr_stream_exact", "ocr_covered", "ocr_exact_cells",
          "char_deficit", "symbol_deficit", "symbol_exact", "symbol_count", "symbol_missing", "symbol_extra")
FLAGS = ("same_layout", "strict_table", "one_cell_off", "one_symbol_short")
COUNTS = (*STAGE_COUNTS, *FLAGS)
FIELDS = ("index", "id", "category", "width", "height", "arm", "source", "result_kind", *COUNTS)
MAIN = ("acc_con", "ocr_exact", "matched_cells")
DRAWS = 20000
SEED = 20261218


def require(condition, detail):
    if not condition:
        raise ValueError(f"Invalid pairing or audit failure: {detail}")


def signed_test(differences):
    """Two-sided paired sign-flip distribution. For binary outcomes this is exact McNemar."""
    observed = abs(int(sum(differences)))
    mass = np.array([1.])
    for d in differences:
        weight = abs(int(d))
        if weight:
            new = np.zeros(len(mass)+2*weight)
            new[:-2*weight] += .5*mass
            new[2*weight:] += .5*mass
            mass = new
    return min(1., float(mass[np.abs(np.arange(len(mass))-len(mass)//2) >= observed].sum()))


def holm(tests):
    """Adjust across all six interventions and all three primary endpoints."""
    previous = 0.
    for i, test in enumerate(sorted(tests, key=lambda x: x["p"])):
        previous = max(previous, min(1., test["p"]*(len(tests)-i)))
        test["p_holm"] = previous


def bootstrap(columns, denominator, draws=DRAWS):
    """Each paired row is one distinct paper. Retain the ratio-of-totals estimand."""
    rng = np.random.default_rng(SEED)
    result = []
    n = len(columns)
    for start in range(0, draws, 250):
        indices = rng.integers(n, size=(min(draws-start, 250), n))
        numerator = columns[indices].sum(axis=1)
        divisor = denominator[indices].sum(axis=1)
        result.append(100*numerator/divisor)
    return np.quantile(np.concatenate(result), [.025, .975], axis=0)


def summarize(rows, draws=DRAWS):
    data = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    control = data[BASE]
    n = len(control)
    papers = {r["id"].split("_table_")[0] for r in control}
    require(len(rows) == n*len(ARMS) and n == len(papers) and n, "duplicate/missing papers")
    summaries = {}
    tests = []
    columns, denominators = [], []
    for arm, group in data.items():
        require(len(group) == n, arm)
        for row, original in zip(group, control, strict=True):
            require(all(row[k] == original[k] for k in
                        ("id", "index", "category", "width", "height", "reference_cells", "symbol_count",
                         "same_layout")), arm)
            require(min(row["width"], row["height"]) > 0, row["id"])
            if arm == "adaptive":
                require(row["source"] in (BASE, "native", "x3"), row["id"])
            else:
                expected = BASE if arm == "strips" and row["height"] <= 320 else arm
                require(row["source"] == expected, row["id"])
            require(row["matched_cells"]-original["matched_cells"] == row["fixed"]-row["broken"], row["id"])
            require(0 <= row["matched_cells"] <= row["reference_cells"], row["id"])
            require(all(row[k] in (0, 1) for k in
                        ("ocr_exact", "ocr_stream_exact", "ocr_covered", "symbol_exact", "acc_con", *FLAGS)), row["id"])
            require(row["acc_con"] == (row["result_kind"] == "exact"), row["id"])
            require(row["strict_table"] == row["acc_con"] * row["same_layout"], row["id"])
            require(row["one_symbol_short"] <= row["one_cell_off"] <=
                    row["same_layout"] * (1 - row["acc_con"]), row["id"])
        totals = {key: sum(r[key] for r in group) for key in COUNTS}
        both = sum(r["ocr_exact"] * r["acc_con"] for r in group)
        totals["raw_and_final"] = {
            "both": both,
            "raw_only": totals["ocr_exact"] - both,
            "final_only": totals["acc_con"] - both,
            "neither": n - totals["ocr_exact"] - totals["acc_con"] + both,
        }
        totals["outcome_counts"] = dict(Counter(r["result_kind"] for r in group))
        totals["raw_only_outcomes"] = dict(Counter(r["result_kind"] for r in group
                                                   if r["ocr_exact"] and not r["acc_con"]))
        totals["by_category"] = {
            k: {"tables": sum(r["category"] == k for r in group),
                "acc_con": sum(r["acc_con"] for r in group if r["category"] == k)}
            for k in ("simple", "complex")
        }
        gains = [(r, b) for r, b in zip(group, control, strict=True) if r["acc_con"] > b["acc_con"]]
        totals["new_full_matches"] = {
            "total": len(gains),
            "baseline_one_cell_off": sum(b["one_cell_off"] for _, b in gains),
            "baseline_one_symbol_short": sum(b["one_symbol_short"] for _, b in gains),
            "baseline_outcomes": dict(Counter(b["result_kind"] for _, b in gains)),
            "raw_became_exact": sum(r["ocr_exact"] > b["ocr_exact"] for r, b in gains),
            "raw_still_inexact": sum(not r["ocr_exact"] and not b["ocr_exact"] for r, b in gains),
        }
        losses = [r for r, b in zip(group, control, strict=True) if r["acc_con"] < b["acc_con"]]
        totals["lost_full_matches"] = {
            "total": len(losses),
            "one_cell_off": sum(r["one_cell_off"] for r in losses),
            "one_symbol_short": sum(r["one_symbol_short"] for r in losses),
            "outcomes": dict(Counter(r["result_kind"] for r in losses)),
        }
        totals.update(tables=n, symbol_covered=sum(not r["symbol_deficit"] for r in group),
                      cell_match=totals["matched_cells"]/totals["reference_cells"],
                      source_counts=dict(Counter(r["source"] for r in group)))
        summaries[arm] = totals
        if arm == BASE:
            continue
        for field in MAIN:
            delta = np.array([r[field]-b[field] for r, b in zip(group, control, strict=True)], dtype=int)
            denom = np.array([r["reference_cells"] if field == "matched_cells" else 1 for r in group])
            columns.append(delta)
            denominators.append(denom)
            tests.append({"arm": arm, "metric": field, "delta_pp": float(100*delta.sum()/denom.sum()),
                          "better_tables": int((delta > 0).sum()), "worse_tables": int((delta < 0).sum()),
                          "tied_tables": int((delta == 0).sum()), "p": signed_test(delta)})
    intervals = bootstrap(np.array(columns).T, np.array(denominators).T, draws)
    for test, interval in zip(tests, intervals.T, strict=True):
        test["ci95_pp"] = interval.tolist()
    holm(tests)
    return {"arms": summaries, "comparisons": tests, "draws": draws, "seed": SEED,
            "adjustment": "Holm, two-sided, 6 interventions x 3 primary metrics"}


def verify_rows(cache, out):
    from run_preprocess_ablation import freeze
    from third_party.tatr import grits

    samples, word_hashes = freeze(cache, out)
    hashes = {(k, a): read_json(out / k / (a+".json")) for a in ARMS for k in ("raw", "results")}
    require(all(set(h) == set(word_hashes) for h in hashes.values()), "hash manifests")
    rows = []
    for sample in samples:
        name = sample["id"]
        fn = name + ".json"
        require(sha(sample["image"]) == sample["image_sha256"], name)
        require(sha(sample["xml"]) == sample["xml_sha256"], name)
        require(sha(cache / "words" / fn) == word_hashes[name], name)
        path = out / "references" / fn
        reference_hash = sha(path)
        gold = read_json(path)["cells"]
        target = grits.cells_to_grid(gold, "cell_text")
        raw_by_arm, by_arm = {}, {}
        for arm in ARMS:
            records = []
            for folder in ("raw", "results"):
                path = out / folder / arm / fn
                require(sha(path) == hashes[folder, arm][name], path)
                records.append(read_json(path))
            raw, row = records
            require(raw["id"] == row["id"] == name and row["index"] == sample["index"], name)
            require(raw["arm"] == row["arm"] == arm and row["source"] == raw["source"], arm)
            require(row["reference_sha256"] == reference_hash, name)
            require(row["raw_sha256"] == hashes["raw", arm][name], name)
            source = raw["source"]
            raw_by_arm[arm], by_arm[arm] = raw["tokens"], row["cells"]
            require(raw_by_arm[arm] == raw_by_arm[source] and by_arm[arm] == by_arm[source], name)
            oracle = raw_metrics(gold, raw["tokens"])
            oracle.update(hit_counts(gold, row["cells"], by_arm[BASE]))
            oracle["acc_con"] = int(grits.cells_to_grid(row["cells"], "text") == target)
            require(set(oracle) == set(STAGE_COUNTS) and all(row[k] == v for k, v in oracle.items()), (name, arm))
            row.update(diagnose(gold, row["cells"], row["acc_con"]))
            row["width"], row["height"] = raw["image_size"]
            rows.append({k: row[k] for k in FIELDS})
        if sample["index"] % 100 == 0:
            print(f"Audited {sample['index']} x {len(ARMS)}", flush=True)
    return rows


def read_public(folder):
    with (folder / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = [(s["index"], s["id"], a) for s in read_json(MANIFEST)["samples"] for a in ARMS]
    for row in rows:
        for k in ("index", "width", "height", *COUNTS):
            row[k] = int(row[k])
    require([(r["index"], r["id"], r["arm"]) for r in rows] == expected, "validation order")
    return rows


def render(folder, dest, summary):
    """Offline viewer. Only public counts and table IDs are embedded."""
    rows = read_public(folder)
    columns = ("index", "id", "category", "reference_cells", "matched_cells",
               "fixed", "broken", "ocr_exact", "acc_con", "symbol_deficit",
               "result_kind", "one_cell_off", "one_symbol_short")
    data = {a: [[r[k] for k in columns] for r in rows if r["arm"] == a] for a in ARMS}
    payload = json.dumps([summary, data], separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("scripts") / "preprocessing.html.in"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(template.read_text(encoding="utf-8").replace("/*RESULTS*/", payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--html", type=Path, help="Optional standalone offline report")
    parser.add_argument("--verify-public", action="store_true")
    args = parser.parse_args()
    folder = args.report
    if args.verify_public:
        stamp = read_json(folder / "config.json")
        require(stamp["raw"]["public_manifest"] == sha(MANIFEST), "sample list")
        require(stamp["metrics_sha256"] == sha(folder / "metrics.csv"), "CSV digest")
        summary = summarize(read_public(folder))
        require(summary == read_json(folder / "summary.json"), "summary")
        if args.html:
            render(folder, args.html, summary)
        print("Verified 1,000 papers, 7,000 outcomes and all 18 paired comparisons.")
        return
    if not args.cache or not args.out:
        parser.error("Full audit needs --cache and --out")
    rows = verify_rows(args.cache, args.out)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    require(read_public(folder) == rows, "CSV roundtrip")
    summary = summarize(rows)
    write_json(folder / "summary.json", summary)
    config = read_json(args.out / "pipeline.json")
    config.update(metrics_sha256=sha(folder / "metrics.csv"), report_sha256=sha(__file__),
                  diagnostic_sha256=sha(Path(__file__).parent / "tatr_ocr/table_diagnostics.py"))
    write_json(folder / "config.json", config)
    if args.html:
        render(folder, args.html, summary)
    print(json.dumps(summary["arms"], indent=2))


if __name__ == "__main__":
    main()
