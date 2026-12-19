"""Extend an image-only run_enhanced_table.py job with an independent second model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
from pathlib import Path
import subprocess

from PIL import Image, ImageOps

from enhance_stages import checked
from run_benchmark import ROOT, read_json, sha, write_json
from run_table_ocr import draw_overlay, venv_python
from specialist_fusion import compact, correspond
from specialist_predict import collect, receipts
from table_readout import check
from tatr_ocr.export import html_document, write_csv
from tatr_ocr.fusion import FEATURES, fuse


def key(c):
    return (tuple(sorted(c["row_nums"])), tuple(sorted(c["column_nums"])))


def reconcile(assigned, previous, current):
    """Transport edits by span, preserving the optimized base model's spacing."""
    initial = {key(c): c for c in assigned["cells"]}
    revised = {key(c): c for c in current["cells"]}
    old = previous["cells"]
    check(len(initial) == len(revised) == len(old) and set(initial) == set(revised) == set(map(key, old)),
          "Reassignment unexpectedly changed topology")
    cells, diffs = [], []
    for index, cell in enumerate(old):
        before, after = initial[key(cell)], revised[key(cell)]
        raw, prior, candidate = before["text"], cell["text"], after["text"]
        value = prior
        if candidate != raw and candidate != prior:
            if prior == raw:
                value = candidate
            elif compact(prior) == compact(raw) and len(compact(candidate)) == len(compact(raw)):
                value = correspond(prior, candidate)
            elif not prior and not raw and candidate:
                value = candidate
            # An independent local reread may already have fixed this word.
            # Keep that result in a substantive three-way conflict.
        if value != prior:
            diffs.append(dict(index=index, previous=prior, updated=value))
            cells.append(dict(after, text=value, ocr_confidence=None))
        else:
            cells.append(cell)
    return dict(current, cells=cells), diffs


def finish(task, *, base, out, export):
    sample, hashes = task
    name = sample["id"]
    dest = out/"result"/(name+".json")
    sources = {k: hashes[k] for k in ("structure", "assigned", "final", "resolved")}
    prediction = checked(out, "resolved", name, sources["resolved"])
    check(prediction["parents"] == {k: hashes[k] for k in ("structure", "enhanced", "medium")}, name)
    check(sha(sample["image"]) == sample["image_sha256"], name)
    if dest.exists():
        obj = read_json(dest)
        check(obj["id"] == name and obj["parents"] == sources, name)
        table = obj["table"]
    else:
        grid, assigned, final = [checked(base, k, name, hashes[k]) for k in ("structure", "assigned", "final")]
        check(assigned["parents"]["enhanced"] == hashes["enhanced"] == final["parents"]["enhanced"], name)
        check(assigned["parents"]["structure"] == hashes["structure"] and
              final["parents"]["assigned"] == hashes["assigned"], name)
        if prediction["changes"]:
            with Image.open(sample["image"]) as src:
                image = ImageOps.exif_transpose(src).convert("RGB")
            current = fuse(grid["objects"], prediction["tokens"], .5, features=FEATURES, image=image)
            table, changes = reconcile(assigned["table"], final["table"], current)
        else:
            table, changes = final["table"], []
        write_json(dest, dict(id=name, parents=sources, table=table, changes=changes,
                              image_sha256=sample["image_sha256"]))
    if export:
        folder = out/"tables"
        folder.mkdir(exist_ok=True, parents=True)
        (folder/(name+".html")).write_text(html_document(name, table), encoding="utf8")
        write_csv(folder/(name+".csv"), table)
        with Image.open(sample["image"]) as src:
            draw_overlay(ImageOps.exif_transpose(src).convert("RGB"), table, prediction["tokens"], folder/(name+".png"))
    return name, sha(dest)


def run(args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    command = [args.ocr_python, "-B", "-X", "utf8", "-u"]
    medium = args.medium or args.out
    if not (medium/"medium.json").exists():
        extra = []
        if args.directml_dir:
            env["PYTHONPATH"] = str(args.directml_dir.resolve())
            extra = ["--directml"]
        subprocess.run(command+[ROOT/"specialist_read.py", "--out", medium, "--manifest", args.base/"images.json",
                                "--workers", "1" if extra else str(args.workers),
                                "--threads", "1" if extra else "2", *extra], env=env, check=True)
    env.pop("PYTHONPATH", None)
    subprocess.run(command+[ROOT/"specialist_predict.py", "--base", args.base, "--out", args.out,
                            "--medium", medium, "--model", args.model, "--workers", str(args.workers)],
                   env=env, check=True)
    tasks = receipts(args.base, medium, args.out, args.model)
    resolved = read_json(args.out/"resolved.json")
    for s, hashes in tasks:
        hashes["resolved"] = resolved[s["id"]]
    with ProcessPoolExecutor(args.workers) as pool:
        fn = partial(finish, base=args.base, out=args.out, export=not args.no_export)
        collect(args.out, "result", pool.map(fn, tasks), len(tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True, help="Image prediction folder from run_enhanced_table.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, default=ROOT/"specialist_model")
    p.add_argument("--medium", type=Path, help="Optional directory with the Medium reading of the identical inputs")
    p.add_argument("--ocr-python", type=Path, default=venv_python(".venv-ocr-v6"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--directml-dir", type=Path, help="Optional extra Python path with onnxruntime-directml")
    p.add_argument("--no-export", action="store_true", help="Skip HTML, CSV and PNG for benchmark batches")
    run(p.parse_args())
