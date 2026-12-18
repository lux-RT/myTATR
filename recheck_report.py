"""Audit the paired outputs and package a self-contained public report."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from preprocess_report import DRAWS, SEED, bootstrap, holm, read_public, signed_test
from recheck_plan import choose, fold
from run_benchmark import ROOT, read_json, sha, write_json
from tatr_ocr.preprocessing_metrics import compact, hit_counts, raw_metrics
from tatr_ocr.table_diagnostics import diagnose

OLD = ROOT / "docs/ocr-preprocessing"
ARMS = "ABCDEFG"
NAMES = ("index", "id", "category", "arm", "recipe", "result_kind", "actions")
NUMBERS = ("reference_cells", "matched_cells", "fixed", "broken", "acc_con", "ocr_exact",
           "ocr_exact_cells", "strict_table", "same_layout", "trimmed_grid", "wrong_cells",
           "one_cell_off", "one_symbol_short", "changed", "local_cells", "reviewed",
           "rescanned", "retained")
FIELDS = NAMES + NUMBERS


def check(flag, message):
    if not flag:
        raise ValueError(f"Failed paired audit: {message}")


def error_count(truth, cells):
    def key(c):
        return tuple(sorted(c["row_nums"])), tuple(sorted(c["column_nums"]))
    a = {key(c): c["cell_text"] for c in truth}
    b = {key(c): c["text"] for c in cells}
    return sum(a[k] != b[k] for k in a) if a.keys() == b.keys() else -1


def collect(cache, native, out):
    from run_recheck import source_records
    from third_party.tatr.grits import cells_to_grid

    jobs = source_records(cache, native, out)
    hashes = {phase: read_json(out / (phase+".json")) for phase in ("single", "combined")}
    rows = []
    for sample, prev, inputs, word_digest in jobs:
        name = sample["id"]
        fn = name+".json"
        records = {}
        for phase in hashes:
            fp = out/phase/fn
            check(sha(fp) == hashes[phase][name], name)
            obj = read_json(fp)
            check(obj["source"] == inputs and obj["category"] == prev["category"], name)
            check(obj["id"] == name and obj["index"] == sample["index"], name)
            records.update(obj["arms"])
        check(list(records) == list(ARMS)+["held"], name)
        raw, old, extra = native/"raw/native"/fn, native/"results/native"/fn, out/"extra"/fn
        check([sha(p) for p in (raw, old, extra)] == inputs, name)
        check(sha(cache/"words"/fn) == word_digest and sha(sample["xml"]) == sample["xml_sha256"], name)
        reference = native/"references"/fn
        baseline = read_json(old)
        check(sha(reference) == baseline["reference_sha256"], name)
        truth = read_json(reference)["cells"]
        initial = raw_metrics(truth, read_json(raw)["tokens"])
        check(all(prev[k] == v for k, v in initial.items()), name)
        target = cells_to_grid(truth, "cell_text")
        before = baseline["cells"]
        check(records["A"]["texts"] == [c["text"] for c in before], name)
        by_recipe = {}
        for arm, row in records.items():
            check(len(row["texts"]) == len(before), name)
            cells = [dict(c, text=t) for c, t in zip(before, row["texts"], strict=True)]
            grid = cells_to_grid(cells, "text")
            exact = int(grid == target)
            def trim(g):
                return [[compact(str(t)) for t in line] for line in g]
            recomputed = dict(acc_con=exact, ocr_exact=initial["ocr_exact"],
                              ocr_exact_cells=initial["ocr_exact_cells"], trimmed_grid=int(trim(grid) == trim(target)),
                              changed=sum(c != b for c, b in zip(cells, before, strict=True)),
                              wrong_cells=error_count(truth, cells),
                              **hit_counts(truth, cells, before), **diagnose(truth, cells, exact))
            check(all(row[k] == v for k, v in recomputed.items()), (name, arm))
            check(by_recipe.setdefault(row["recipe"], row) == row, (name, arm))
            rows.append(dict(index=sample["index"], id=name, arm=arm, category=prev["category"],
                             recipe=row["recipe"], result_kind=row["result_kind"],
                             actions=json.dumps(row["actions"], sort_keys=True, separators=(",", ":")),
                             **{k: row[k] for k in NUMBERS}))
        if sample["index"] % 200 == 0:
            print("Verified", sample["index"], "tables", flush=True)
    return rows


def summary(rows, draws=DRAWS):
    group = {a: [r for r in rows if r["arm"] == a] for a in [*ARMS, "held"]}
    control = group["A"]
    n = len(control)
    check(n and len(rows) == 8*n and len({r["id"].split("_table_")[0] for r in control}) == n, "paper list")
    for a, entries in group.items():
        check(len(entries) == n, a)
        for i, (r, b) in enumerate(zip(entries, control, strict=True), 1):
            check(r["index"] == i and all(r[k] == b[k] for k in
                  ("id", "category", "reference_cells", "ocr_exact", "ocr_exact_cells", "same_layout")), i)
            check(0 <= r["matched_cells"] <= r["reference_cells"], i)
            check(r["matched_cells"]-b["matched_cells"] == r["fixed"]-r["broken"], i)
            check(r["acc_con"] in [0, 1] and r["ocr_exact"] in [0, 1], i)
            check((r["wrong_cells"] >= 0) == bool(r["same_layout"]), i)
            check(r["strict_table"] == int(r["wrong_cells"] == 0), i)
            check(r["one_cell_off"] == int(r["wrong_cells"] == 1), i)
            check(r["strict_table"] <= r["acc_con"] <= r["trimmed_grid"], i)
            if a == "A":
                check(r["changed"] == r["fixed"] == r["broken"] == 0 and r["reviewed"] <= 16, i)
            if a == "C":
                check(r["reviewed"] >= b["reviewed"], i)
            if a in "DEF":
                check(r["reviewed"] == b["reviewed"] and r["local_cells"] == b["local_cells"], i)
    scorelist = [{a: (group[a][i]["acc_con"], group[a][i]["matched_cells"]) for a in "ABCDEF"}
                 for i in range(n)]
    plan = choose(scorelist)
    for i in range(n):
        recipes = {"A": "", **{k:k for k in "BCDEF"}, "G": plan["full"], "held": plan["folds"][fold(i+1)]}
        seen = {}
        for a, recipe in recipes.items():
            r = group[a][i]
            check(r["recipe"] == recipe, ("recipe", a, i))
            vals = [r[k] for k in NUMBERS + ("result_kind", "actions")]
            check(seen.setdefault(recipe, vals) == vals, (i, a))
    arms, tests, cols, denoms = {}, [], [], []
    for arm, entries in group.items():
        totals = {k: sum(r[k] for r in entries) for k in NUMBERS if k != "wrong_cells"}
        wins = [b for b, r in zip(control, entries) if r["acc_con"] > b["acc_con"]]
        losses = [r for b, r in zip(control, entries) if r["acc_con"] < b["acc_con"]]
        acts = Counter()
        for r in entries:
            acts.update(json.loads(r["actions"]))
        totals.update(tables=n, hit_rate=totals["matched_cells"]/totals["reference_cells"],
                      exact_rate=totals["acc_con"]/n, gained=len(wins), lost=len(losses),
                      net=len(wins)-len(losses), gains_from_one=sum(b["one_cell_off"] for b in wins),
                      losses_to_one=sum(r["one_cell_off"] for r in losses),
                      changed_tables=sum(r["changed"] > 0 for r in entries),
                      raw_and_final=sum(r["ocr_exact"]*r["acc_con"] for r in entries),
                      gains_from_raw_exact=sum(r["ocr_exact"] for r in wins),
                      errors=dict(Counter(r["result_kind"] for r in entries)), actions=dict(acts),
                      by_type={k: sum(r["acc_con"] for r in entries if r["category"] == k)
                               for k in ("simple", "complex")})
        arms[arm] = totals
        if arm == "A":
            continue
        for metric in ("acc_con", "matched_cells"):
            diff = np.array([r[metric]-b[metric] for r, b in zip(entries, control)])
            denom = np.array([r["reference_cells"] if metric == "matched_cells" else 1 for r in entries])
            cols.append(diff)
            denoms.append(denom)
            test = dict(arm=arm, metric=metric, delta_pp=float(100*diff.sum()/denom.sum()))
            if arm in "BCDEF":
                test["p"] = signed_test(diff)
            tests.append(test)
    intervals = bootstrap(np.array(cols).T, np.array(denoms).T, draws)
    for t, interval in zip(tests, intervals.T, strict=True):
        t["ci95_pp"] = interval.tolist()
    holm([t for t in tests if "p" in t])
    return dict(arms=arms, comparisons=tests, recipes=plan, draws=draws, seed=SEED,
                adjustment="Holm over 5 single changes x 2 variable outcomes. G and held descriptive only.")


def read_rows(folder):
    rows = []
    original = [r for r in read_public(OLD) if r["arm"] == "native"]
    for filename, arms in (("metrics.csv", ARMS), ("selection-check.csv", ["held"])):
        with (folder / filename).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            check(reader.fieldnames == list(FIELDS), filename)
            data = list(reader)
        check(len(data) == len(original)*len(arms), filename)
        for i, r in enumerate(data):
            for key in NUMBERS+("index",):
                r[key] = int(r[key])
            old = original[i//len(arms)]
            check(r["arm"] == arms[i % len(arms)] and r["id"] == old["id"], filename)
            if r["arm"] == "A":
                shared = (set(r) & set(old)) - {"fixed", "broken", "arm"}
                check(all(r[key] == old[key] for key in shared), r["id"])
        rows.extend(data)
    return rows


def publish(args):
    folder = args.report
    files = ("metrics.csv", "selection-check.csv")
    if not args.verify_public:
        check(args.cache and args.native and args.out, "Missing frozen inputs")
        rows = collect(args.cache, args.native, args.out)
        result = summary(rows)
        check(result["recipes"] == read_json(args.out/"recipes.json"), "combination")
        folder.mkdir(parents=True, exist_ok=True)
        for filename, held in zip(files, (False, True)):
            with (folder/filename).open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(r for r in rows if (r["arm"] == "held") == held)
        check(read_rows(folder) == sorted(rows, key=lambda r: r["arm"] == "held"), "CSV roundtrip")
        stamp = read_json(args.out/"experiment.json")
        stamp.update(csv={file: sha(folder/file) for file in files}, report_sha256=sha(__file__))
        write_json(folder/"config.json", stamp)
        write_json(folder/"summary.json", result)
    else:
        stamp = read_json(folder/"config.json")
        check(stamp["baseline_csv"] == sha(OLD/"metrics.csv"), "A baseline digest")
        check(stamp["csv"] == {file: sha(folder/file) for file in files}, "published CSV digests")
        rows = read_rows(folder)
        result = summary(rows)
        check(result == read_json(folder/"summary.json"), "published statistics")
    if args.html:
        keys = ("index", "id", "acc_con", "matched_cells", "fixed", "broken", "wrong_cells",
                "reference_cells", "ocr_exact", "result_kind", "reviewed", "changed")
        matrix = {a: [[r[k] for k in keys] for r in rows if r["arm"] == a] for a in ARMS}
        data = json.dumps([result, matrix], separators=(",", ":")).replace("<", "\\u003c")
        template = (ROOT/"scripts/recheck.html.in").read_text(encoding="utf-8")
        args.html.parent.mkdir(exist_ok=True, parents=True)
        args.html.write_text(template.replace("/*RESULTS*/", data), encoding="utf-8")
    print("Verified 1,000 papers, 7,000 primary outcomes and 1,000 selection checks.")
    for k, t in result["arms"].items():
        print(k, t["acc_con"], t["gained"], t["lost"], t["matched_cells"], t["ocr_exact"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "native", "out", "report", "html"):
        parser.add_argument("--"+key, type=Path, required=key == "report")
    parser.add_argument("--verify-public", action="store_true")
    publish(parser.parse_args())
