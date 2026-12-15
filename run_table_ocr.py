"""Recognize structure and text in cropped tables using local TATR + OCR."""
import argparse
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from tatr_ocr.inputs import default_model_dir, resolve_images, validate_stems

ROOT = Path(__file__).resolve().parent


def venv_python(name):
    return ROOT / name / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def draw_overlay(image, table, tokens, path):
    from PIL import ImageDraw
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for cell in table["cells"]:
        merged = len(cell["row_nums"]) * len(cell["column_nums"]) > 1
        draw.rectangle(cell["bbox"], outline="#bb2588" if merged else "#176fba", width=2)
    for token in tokens:
        draw.rectangle(token["bbox"], outline="#16a070", width=1)
    canvas.save(path)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", type=Path, help="One or more cropped table images")
    parser.add_argument("--image-dir", type=Path, default=ROOT / "sample_images",
                        help="Image directory; defaults to the ten bundled samples")
    parser.add_argument("--model-dir", type=Path, default=default_model_dir(ROOT))
    parser.add_argument("--ocr-python", type=Path, default=venv_python(".venv-ocr-v6"))
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--ocr-scale", type=float, default=2.0)
    parser.add_argument("--threads", type=int, default=4)
    add_refinement_options(parser)
    return parser


def add_refinement_options(parser):
    """Use the same switches for individual images and the benchmark."""
    from tatr_ocr.fusion import FEATURES

    parser.add_argument("--postprocess", nargs="+", choices=(*FEATURES, "all"), default=[],
                        help="Enable individual postprocessing rules or all. Default: original pipeline.")
    parser.add_argument("--cell-ocr", action="store_true",
                        help="Re-read predicted cells and fuse candidates. Implies --postprocess all "
                             "unless individual rules are specified.")
    parser.add_argument("--character-ocr", action="store_true",
                        help="Add protected character-level decoding at two scales. Implies --cell-ocr.")
    parser.add_argument("--layout-refine", action="store_true",
                        help="Reconcile crossing text boxes and visible gaps. Implies --character-ocr.")


def resolve_refinements(args):
    from tatr_ocr.fusion import FEATURES

    args.character_ocr = args.character_ocr or args.layout_refine
    args.cell_ocr = args.cell_ocr or args.character_ocr
    if "all" in args.postprocess or (args.cell_ocr and not args.postprocess):
        args.postprocess = list(FEATURES)


def second_pass(args, images, results):
    """Batch the local reads in the OCR environment, keeping the first pass intact."""
    from cell_ocr import table_digest
    from run_benchmark import read_json, sha, write_json
    from tatr_ocr.candidate_fusion import combine
    from tatr_ocr.export import html_document, write_csv

    first, candidates = args.out / "first-pass", args.out / "cell-candidates"
    manifest = first / "manifest.json"
    samples = [{"id": f"{n:04}-{path.stem}", "image": str(path.resolve()), "image_sha256": sha(path)}
               for n, path in enumerate(images, 1)]
    write_json(manifest, {"samples": samples})
    subprocess.run([str(args.ocr_python.resolve()), str(ROOT / "cell_ocr.py"),
                    "--manifest", str(manifest.resolve()), "--tables", str(first.resolve()),
                    "--out", str(candidates.resolve()), "--threads", str(args.threads)],
                   check=True, cwd=ROOT)
    for sample, result in zip(samples, results, strict=True):
        stem = Path(sample["image"]).stem
        data = read_json(first / (sample["id"] + ".json"))
        local = read_json(candidates / (sample["id"] + ".json"))
        if (local["image_sha256"] != sample["image_sha256"] or local["id"] != sample["id"]
                or local["table_sha256"] != table_digest(data["table"])):
            raise ValueError(f"Inconsistent local OCR record for {stem}")
        start = perf_counter()
        table = combine(data["table"], local["candidates"])
        data["seconds"].update(cell_ocr=local["seconds"], candidate_fusion=perf_counter()-start)
        data["table"] = table
        write_json(args.out / (stem + ".json"), data)
        (args.out / (stem + ".html")).write_text(html_document(stem, table), encoding="utf-8")
        write_csv(args.out / (stem + ".csv"), table)
        result.update(seconds=data["seconds"], cell_ocr=table["cell_ocr"],
                      populated_cells=sum(bool(c["text"]) for c in table["cells"]))


def character_pass(args, results):
    """Keep the cell-pass predictions and use only crops and text for refinement."""
    from PIL import Image, ImageOps
    from cell_ocr import table_digest
    from review_character_changes import changes, write_review
    from run_benchmark import read_json, sha, write_json
    from tatr_ocr.character_fusion import refine
    from tatr_ocr.character_marks import point_candidates
    from tatr_ocr.export import html_document, write_csv
    from tatr_ocr.layout_refinement import refine_layout

    manifest = args.out / "first-pass" / "manifest.json"
    samples = read_json(manifest)["samples"]
    before, candidates = args.out / "before-character", args.out / "character-candidates"
    for sample in samples:
        stem = Path(sample["image"]).stem
        write_json(before / (sample["id"] + ".json"), read_json(args.out / (stem + ".json")))
    subprocess.run([str(args.ocr_python.resolve()), str(ROOT / "character_ocr.py"),
                    "--manifest", str(manifest.resolve()), "--tables", str(before.resolve()),
                    "--out", str(candidates.resolve()), "--threads", str(args.threads)],
                   check=True, cwd=ROOT)
    review, layout_review = [], []
    layout = getattr(args, "layout_refine", False)
    for sample, result in zip(samples, results, strict=True):
        path = Path(sample["image"])
        filename = sample["id"] + ".json"
        data, local = read_json(before / filename), read_json(candidates / filename)
        if (local["id"] != sample["id"] or local["table_sha256"] != table_digest(data["table"])
                or local["image_sha256"] != sample["image_sha256"] or sha(path) != local["image_sha256"]):
            raise ValueError(f"Inconsistent character OCR record for {path.stem}")
        start = perf_counter()
        with Image.open(path) as raw:
            points = point_candidates(ImageOps.exif_transpose(raw), data["table"]["cells"])
        table = refine(data["table"], local["rows"], points)
        data["seconds"].update(character_ocr=local["seconds"], character_fusion=perf_counter()-start)
        review.extend(changes(path, path.name, table))
        if layout:
            write_json(args.out / "before-layout" / filename, dict(data, table=table))
            start = perf_counter()
            with Image.open(path) as raw:
                table = refine_layout(table, data["tokens"], ImageOps.exif_transpose(raw))
            data["seconds"]["layout_refinement"] = perf_counter()-start
            result["layout_refinement"] = table["layout_refinement"]
            layout_review.extend(changes(path, path.name, table, layout=True))
        data["table"] = table
        write_json(args.out / (path.stem + ".json"), data)
        (args.out / (path.stem + ".html")).write_text(html_document(path.stem, table), encoding="utf-8")
        write_csv(args.out / (path.stem + ".csv"), table)
        result.update(seconds=data["seconds"], character_ocr=table["character_ocr"],
                      populated_cells=sum(bool(c["text"]) for c in table["cells"]))
    write_review(candidates / "review.html", review)
    if layout:
        write_review(args.out / "before-layout/review.html", layout_review, layout=True)


def main():
    parser = build_parser()
    args = parser.parse_args()
    resolve_refinements(args)
    if not 0 < args.threshold <= 1 or not 1 <= args.threads <= 64 or not 0 < args.ocr_scale <= 4:
        parser.error("threshold must be in (0,1], threads in [1,64], OCR scale in (0,4]")
    try:
        images = resolve_images(args.images, args.image_dir)
    except ValueError as error:
        parser.error(str(error))
    for path in images + [args.ocr_python, args.model_dir / "model.safetensors"]:
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    try:
        validate_stems(images)
    except ValueError as error:
        parser.error(str(error))
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Output directory is not empty; choose a new --out to preserve earlier results")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Starting TATR + OCR on {len(images)} images.", flush=True)

    # OCR is isolated from the established torch/Transformers environment.
    subprocess.run([str(args.ocr_python.resolve()), str(ROOT / "ocr_worker.py"),
                    "--images", *map(str, images), "--output", str((args.out / "ocr.json").resolve()),
                    "--scale", str(args.ocr_scale), "--threads", str(args.threads)],
                   check=True, cwd=ROOT)
    ocr = json.loads((args.out / "ocr.json").read_text(encoding="utf-8"))
    by_path = {r["image"]: r for r in ocr["images"]}

    import torch
    from PIL import Image, ImageOps
    from transformers import AutoImageProcessor, TableTransformerForObjectDetection
    from tatr_ocr.fusion import fuse
    features = args.postprocess
    from tatr_ocr.export import html_document, write_csv

    torch.set_num_threads(args.threads)
    start = perf_counter()
    processor = AutoImageProcessor.from_pretrained(args.model_dir, local_files_only=True, use_fast=False)
    model = TableTransformerForObjectDetection.from_pretrained(
        args.model_dir, local_files_only=True, use_pretrained_backbone=False).eval()
    load_seconds = perf_counter() - start
    results = []
    first = args.out / "first-pass" if args.cell_ocr else args.out
    first.mkdir(exist_ok=True)
    for image_index, path in enumerate(images, 1):
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        record = by_path[str(path)]
        if list(image.size) != record["image_size"]:
            raise ValueError("TATR and OCR image coordinate systems do not match")
        start = perf_counter()
        inputs = processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
        if not torch.isfinite(outputs.logits).all() or not torch.isfinite(outputs.pred_boxes).all():
            raise ValueError("TATR returned non-finite predictions")
        prediction = processor.post_process_object_detection(
            outputs, threshold=args.threshold, target_sizes=[(image.height, image.width)])[0]
        objects = [{"label": model.config.id2label[int(label)], "score": float(score),
                    "bbox": [float(v) for v in bbox]} for label, score, bbox in
                   zip(prediction["labels"], prediction["scores"], prediction["boxes"])]
        tatr_seconds = perf_counter() - start
        start = perf_counter()
        table = fuse(objects, record["tokens"], args.threshold, features=features, image=image)
        fusion_seconds = perf_counter() - start
        result = {"image": path.name, "size": list(image.size), "structure_threshold": args.threshold,
                  "objects": objects, "tokens": record["tokens"], "table": table,
                  "seconds": {"ocr": record["seconds"], "tatr": round(tatr_seconds, 4),
                              "fusion": round(fusion_seconds, 4)}}
        label = f"{image_index:04}-{path.stem}" if args.cell_ocr else path.stem
        (first / f"{label}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        (first / f"{label}.html").write_text(html_document(path.stem, table), encoding="utf-8")
        write_csv(first / f"{label}.csv", table)
        draw_overlay(image, table, record["tokens"], args.out / f"{path.stem}_overlay.png")
        results.append({"image": path.name, "rows": table["rows"], "columns": table["columns"],
                        "cells": len(table["cells"]), "populated_cells": sum(bool(c["text"]) for c in table["cells"]),
                        "ocr_tokens": len(record["tokens"]), "assigned_tokens": table["assigned_tokens"],
                        "unassigned_tokens": len(table["unassigned_tokens"]),
                        "ambiguous_tokens": len(table["ambiguous_token_indices"]), "seconds": result["seconds"]})
        print(f"[{image_index}/{len(images)}] TATR+OCR {path.stem}: {table['rows']} rows x {table['columns']} columns, "
              f"{table['assigned_tokens']}/{len(record['tokens'])} text boxes assigned", flush=True)
    if args.cell_ocr:
        del model, processor
        second_pass(args, images, results)
    if args.character_ocr:
        character_pass(args, results)
    summary = {"device": "cpu", "postprocess": sorted(features), "cell_ocr": args.cell_ocr,
               "tatr": "microsoft/table-transformer-structure-recognition",
               "torch": torch.__version__, "transformers": version("transformers"),
               "ocr_engine": ocr["engine"], "ocr_version": ocr["version"],
               "ocr_model_family": ocr["model_family"], "ocr_model_tier": ocr["model_tier"],
               "ocr_models": ocr["models"], "ocr_orientation_classifier": ocr["orientation_classifier"],
               "onnxruntime_version": ocr["onnxruntime_version"], "ocr_scale": args.ocr_scale,
               "model_load_seconds": round(load_seconds, 4), "images": results,
               "limitations": "Cropped-table smoke test; token assignment rate is NOT OCR accuracy or GriTS."}
    if args.character_ocr:
        summary["character_ocr"] = True
    if args.layout_refine:
        summary["layout_refinement"] = True
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Outputs: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
