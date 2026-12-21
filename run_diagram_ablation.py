"""Run or verify the fixed, paired 1,000-table ablation of the nine diagram modules."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

# Linked worktrees can share the same interpreter paths as run_specialist.bat.
LOCAL = Path(__file__).resolve().with_name("run_specialist.local.json")
if __name__ == "__main__" and LOCAL.is_file():
    options = json.loads(LOCAL.read_text(encoding="utf-8-sig"))
    if "tatr_python" in options and not os.environ.get("TATR_PYTHON"):
        interpreter = LOCAL.parent / options["tatr_python"]
        if not interpreter.samefile(sys.executable):
            raise SystemExit(subprocess.call([interpreter, "-B", "-u", "-X", "utf8", __file__, *sys.argv[1:]]))

import numpy as np

import diagram_ablation as experiment
import run_benchmark as benchmark
from enhance_inputs import prepare
from preprocess_ocr import MANIFEST, validation
from run_benchmark import ROOT, WORDS_SHA256, read_json, sha, write_json
from run_table_ocr import venv_python
from table_readout import check
from tatr_ocr.benchmark import ground_truth
from tatr_ocr.cell_metrics import nonempty
from tatr_ocr.conflict import slot_counts
from third_party.tatr.grits import cells_to_grid

ARMS = experiment.ARMS
REPORT = ROOT/"docs/diagram-ablation"
DRAWS, SEED = 10000, 20261221


def measures(truth, arms):
    """AccCon=1 iff the expanded content grids agree, including whitespace."""
    check(tuple(arms) == ARMS, "Expected the full model and exactly nine leave-one-out runs")
    gold = nonempty(truth)
    target = cells_to_grid(truth, "cell_text")
    rows = []
    for arm, values in arms.items():
        cells = [dict(row_nums=r, column_nums=c, text=t) for r, c, t in values]
        grid = cells_to_grid(cells, "text")
        hits = gold & nonempty(cells)
        if arm == "full":
            full = hits
        slots = slot_counts(cells)
        invalid = len(slots) != len(grid)*len(grid[0]) or max(slots.values()) != 1
        rows.append(dict(arm=arm, reference=gold.total(), matched=hits.total(),
                         exact=int(target == grid), invalid_grid=int(invalid),
                         full_only=(full-hits).total(), arm_only=(hits-full).total()))
    return rows


def score_item(task, *, out, cache):
    sample, pred_hash, word_hash = task
    name = sample["id"]
    fn = name+".json"
    path = out/"predictions"/(fn+".gz")
    check(sha(path) == pred_hash, f"Changed prediction for {name}")
    data = json.loads(gzip.decompress(path.read_bytes()))
    check(data["id"] == name and sha(sample["xml"]) == sample["xml_sha256"], name)
    words = cache/"words"/fn
    check(sha(words) == word_hash, f"Changed reference for {name}")
    truth, _ = ground_truth(sample["xml"], read_json(words))
    return [dict(index=sample["index"], id=name, **r) for r in measures(truth, data["arms"])]


def paired_intervals(reference, matched, exact):
    """Paired bootstrap over papers. Recompute the pooled cell denominator on each draw."""
    rng = np.random.default_rng(SEED)
    diffs = np.hstack((reference[:, None], matched[:, :1]-matched, exact[:, :1]-exact))
    sums = []
    for _ in range(DRAWS // 100):
        indices = rng.integers(len(reference), size=(100, len(reference)))
        sums.append(diffs[indices].sum(axis=1))
    values = np.vstack(sums)
    check(np.all(values[:, 0] > 0), "Empty reference sample")
    scores = np.hstack((values[:, 1:1+len(ARMS)]/values[:, :1],
                        values[:, 1+len(ARMS):]/len(reference)))
    return np.percentile(100*scores, [2.5, 97.5], axis=0).round(5).T.tolist()


def summarize(rows, samples):
    check(len(rows) == len(samples)*len(ARMS), "Incomplete score matrix")
    check(len({s["id"].split("_table_")[0] for s in samples}) == len(samples), "Duplicate papers")
    groups = [rows[i:i+len(ARMS)] for i in range(0, len(rows), len(ARMS))]
    for sample, group in zip(samples, groups, strict=True):
        check(tuple(r["arm"] for r in group) == ARMS, "Missing or reordered variant")
        full = group[0]
        for r in group:
            check((r["index"], r["id"]) == (sample["index"], sample["id"]), "Unpaired images")
            check(0 <= r["matched"] <= r["reference"] == full["reference"], "Invalid cell counts")
            check(r["exact"] in (0, 1) and r["invalid_grid"] in (0, 1), "Invalid table flags")
            check(0 <= r["full_only"] <= full["matched"] and 0 <= r["arm_only"] <= r["matched"]
                  and full["matched"]-r["matched"] == r["full_only"]-r["arm_only"], "Unpaired hits")
        check(full["full_only"] == full["arm_only"] == 0, "Invalid full reference")
    ref = np.array([g[0]["reference"] for g in groups], dtype=np.int64)
    matched = np.array([[r["matched"] for r in g] for g in groups], dtype=np.int64)
    exact = np.array([[r["exact"] for r in g] for g in groups], dtype=np.int64)
    intervals = paired_intervals(ref, matched, exact)
    results = {}
    for j, arm in enumerate(ARMS):
        wins = int((exact[:, 0] > exact[:, j]).sum())
        losses = int((exact[:, 0] < exact[:, j]).sum())
        delta = int((matched[:, 0]-matched[:, j]).sum())
        cells, tables = int(matched[:, j].sum()), int(exact[:, j].sum())
        results[arm] = dict(matched=cells, cell_pct=round(100*cells/int(ref.sum()), 6),
                            exact=tables, exact_pct=round(100*tables/len(groups), 6),
                            invalid_grids=sum(g[j]["invalid_grid"] for g in groups),
                            cells_full_only=sum(g[j]["full_only"] for g in groups),
                            cells_arm_only=sum(g[j]["arm_only"] for g in groups),
                            net_cells=delta, gain_cell_pp=round(100*delta/int(ref.sum()), 6),
                            gain_cell_95=intervals[j], tables_full_only=wins, tables_arm_only=losses,
                            gain_exact_pp=round(100*(wins-losses)/len(groups), 6), gain_exact_95=intervals[len(ARMS)+j])
    return dict(tables=len(groups), reference_cells=int(ref.sum()), bootstrap_draws=DRAWS,
                bootstrap_seed=SEED, comparison="full minus arm, percentage points", results=results)


def verify(report):
    cfg = read_json(report/"config.json")
    check(sha(MANIFEST) == cfg["manifest"], "Validation split changed")
    check(sha(report/"metrics.csv") == cfg["metrics"], "Per-table scores changed")
    with (report/"metrics.csv").open(encoding="utf-8", newline="") as fp:
        rows = [{k: v if k in ("arm", "id") else int(v) for k, v in r.items()} for r in csv.DictReader(fp)]
    summary = summarize(rows, read_json(MANIFEST)["samples"])
    check(summary == read_json(report/"summary.json"), "Summary does not match scores")
    return summary


def score(out, cache, workers):
    # No reference words or XML are opened before all ten predictions per image are sealed.
    receipt = out/"predictions.json"
    hashes = read_json(receipt)
    samples = validation(cache)
    ids = {s["id"] for s in samples}
    provenance = read_json(cache/"words-provenance.json")
    check(provenance["archive_sha256"] == WORDS_SHA256, "Unexpected words archive")
    check(len(samples) == len(ids) == 1000 and set(hashes) == ids == set(provenance["files"]), "Unpaired data")
    jobs = [(s, hashes[s["id"]], provenance["files"][s["id"]]) for s in samples]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        fn = partial(score_item, out=out, cache=cache)
        for i, group in enumerate(pool.map(fn, jobs), 1):
            rows.extend(group)
            if i % 100 == 0:
                print(f"Scored {i}/{len(jobs)}", flush=True)
    summary = summarize(rows, samples)
    folder = out/"report"
    folder.mkdir(exist_ok=True)
    path = folder/"metrics.csv"
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    cfg = read_json(out/"run.json")
    # Compare the code across Windows and LF-normalized Git checkouts.
    for name in ("diagram_ablation.py", "run_diagram_ablation.py", "run_benchmark.py"):
        source = (ROOT/name).read_bytes().replace(b"\r\n", b"\n")
        cfg["sources"][name] = sha256(source).hexdigest()
    cfg.update(metrics=sha(path), predictions=sha(receipt), manifest=sha(MANIFEST),
               reference_archive=WORDS_SHA256)
    write_json(folder/"config.json", cfg)
    write_json(folder/"summary.json", summary)
    return verify(folder)


def prepare_validation(cache, data):
    """Generate only the image manifest, TATR objects and the scoring references."""
    opts = SimpleNamespace(out=cache, data=data, stage="validation", split="val", count=1000,
                           seed=20261215, current_only=True, threads=2)
    cache.mkdir(parents=True, exist_ok=True)
    if not (cache/"manifest.json").exists():
        benchmark.prepare(opts)
    samples = validation(cache)
    if not (cache/"words-provenance.json").exists():
        benchmark.words(opts)
    if not all((cache/"predictions"/(s["id"]+".json")).is_file() for s in samples):
        benchmark.predict(opts)


def run(args):
    if args.verify:
        return verify(args.verify)
    if not args.cache:
        args.cache = args.out/"validation"
        prepare_validation(args.cache, args.data)
    base, medium = args.base or args.out/"small", args.medium or args.out/"medium"
    python = [str(args.ocr_python.resolve()), "-B", "-X", "utf8", "-u"]
    check(args.ocr_python.is_file(), f"Missing OCR interpreter: {args.ocr_python}")
    if not args.base:
        prepare(SimpleNamespace(out=base, validation_cache=args.cache))
        if not (base/"readout.json").exists():
            subprocess.run([*python, ROOT/"table_readout.py", "--manifest", base/"images.json",
                            "--out", base, "--workers", str(args.workers), "--threads", "2"], check=True)
    samples = validation(args.cache)
    images = read_json(base/"images.json")["samples"]
    check(all((a["id"], a["image_sha256"]) == (b["id"], b["image_sha256"])
              for a, b in zip(samples, images, strict=True)), "Validation images differ")
    if not args.medium and not (medium/"medium.json").exists():
        env, extra = os.environ.copy(), []
        if args.directml_dir:
            env["PYTHONPATH"] = str(args.directml_dir.resolve())
            extra = ["--directml"]
        subprocess.run([*python, ROOT/"specialist_read.py", "--manifest", base/"images.json",
                        "--out", medium, "--workers", "1" if extra else str(args.workers),
                        "--threads", "1" if extra else "2", *extra], env=env, check=True)
    subprocess.run([*python, ROOT/"diagram_ablation.py", "--base", base, "--medium", medium,
                    "--out", args.out, "--workers", str(args.workers), "--threads", "2"], check=True)
    return score(args.out, args.cache, args.workers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", nargs="?", const=REPORT, type=Path, help="Rebuild the summary from a scored CSV")
    p.add_argument("stage", nargs="?", choices=("diagram",), help=argparse.SUPPRESS)
    p.add_argument("--cache", type=Path, help="Existing validation-1000-seed20261215 cache")
    p.add_argument("--data", type=Path, default=benchmark.DEFAULT_DATA, help="PubTables-1M structure data")
    p.add_argument("--ocr-python", type=Path, default=venv_python(".venv-ocr-v6"))
    p.add_argument("--out", type=Path, default=ROOT/"outputs/diagram-ablation")
    p.add_argument("--base", type=Path, help="Existing structure and raw Small reads (optional)")
    p.add_argument("--medium", type=Path, help="Existing raw Medium reads (optional)")
    p.add_argument("--directml-dir", type=Path, help="Use a separate DirectML runtime for Medium")
    p.add_argument("--workers", type=int, default=3)
    if LOCAL.is_file():
        paths = read_json(LOCAL)
        p.set_defaults(**{k: ROOT/paths[k] for k in ("ocr_python", "directml_dir") if k in paths})
    args = p.parse_args()
    if not 1 <= args.workers <= 16:
        p.error("Expected 1 to 16 workers")
    summary = run(args)
    print(f"{summary['tables']} tables, {summary['reference_cells']} nonempty reference cells")
    for arm, r in summary["results"].items():
        print(f"{arm:12} {r['matched']:5} {r['cell_pct']:8.4f}% {r['exact']:3} {r['gain_cell_pp']:+.4f} pp")


if __name__ == "__main__":
    main()
