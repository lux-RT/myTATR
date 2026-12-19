"""Recognize cropped table images with unchanged PP-OCRv6 Small and TATR weights."""
import argparse
from pathlib import Path
import subprocess

from PIL import Image, ImageOps

from enhance_inputs import prepare
from enhance_stages import checked, run_stage
from run_benchmark import ROOT, emit, read_json, sha
from run_table_ocr import draw_overlay, venv_python
from table_readout import check
from tatr_ocr.export import html_document, write_csv
from tatr_ocr.fusion import FEATURES, fuse
from tatr_ocr.inputs import default_model_dir


def assign(image, structure, enhanced):
    table = fuse(structure["objects"], enhanced["tokens"], .5, features=FEATURES, image=image)
    return {"table": table}


def export_tables(out, samples):
    folder = out/"tables"
    folder.mkdir(exist_ok=True)
    hashes = {p: read_json(out/(p+".json")) for p in ("final", "enhanced")}
    for s in samples:
        name = s["id"]
        table = checked(out, "final", name, hashes["final"][name])["table"]
        tokens = checked(out, "enhanced", name, hashes["enhanced"][name])["tokens"]
        (folder/(name+".html")).write_text(html_document(name, table), encoding="utf-8")
        write_csv(folder/(name+".csv"), table)
        with Image.open(s["image"]) as src:
            draw_overlay(ImageOps.exif_transpose(src).convert("RGB"), table, tokens, folder/(name+".png"))
    emit(f"Exports: {folder}")


def run(args):
    out = args.out
    samples = prepare(args)
    flags = ["--out", out, "--workers", str(args.workers), "--threads", str(args.threads)]

    def invoke(script, *extra):
        subprocess.run([args.ocr_python, "-B", "-X", "utf8", "-u", ROOT/script, *flags, *extra], check=True)

    if not (out/"readout.json").exists():
        invoke("table_readout.py", "--manifest", out/"images.json")
    else:
        # Do not re-read images or silently bless edited JSON on resume.
        readout = read_json(out/"readout.json")
        check(set(readout) == {s["id"] for s in samples}, "Incomplete readout")
        for name, digest in readout.items():
            check(sha(out/"readout"/(name+".json")) == digest, name)
    invoke("table_enhance_worker.py", "--phase", "enhanced")
    run_stage(out, "assigned", args.workers, args.threads, assign)
    cache = ["--crop-cache", *args.crop_cache] if args.crop_cache else []
    invoke("table_enhance_worker.py", "--phase", "final", *cache)
    if args.export or not args.validation_cache:
        export_tables(out, samples)
    emit(f"Finished {len(samples)} tables. Outputs: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images", nargs="+", type=Path)
    inputs.add_argument("--image-dir", type=Path)
    inputs.add_argument("--validation-cache", type=Path, help="Fixed 1,000-image validation manifest and TATR predictions")
    parser.add_argument("--model-dir", type=Path, default=default_model_dir(ROOT))
    parser.add_argument("--ocr-python", type=Path, default=venv_python(".venv-ocr-v6"))
    parser.add_argument("--out", type=Path, required=True, help="New job directory or matching job to resume")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--export", action="store_true", help="Also export CSV, HTML and PNG in validation mode")
    parser.add_argument("--crop-cache", type=Path, nargs=2, metavar=("NATIVE", "RECHECK"),
                        help="Reuse identical downstream OCR batches from the two previous validation runs")
    args = parser.parse_args()
    if args.crop_cache and not args.validation_cache:
        parser.error("--crop-cache requires --validation-cache")
    if not (1 <= args.workers <= 32 and 1 <= args.threads <= 64):
        parser.error("Expected 1–32 workers and 1–64 threads per worker")
    run(args)


if __name__ == "__main__":
    main()
