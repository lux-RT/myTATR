"""Make the image-only job list and put predicted TATR geometry in image coordinates."""
from PIL import Image, ImageOps

from preprocess_ocr import validation
from run_benchmark import ROOT, read_json, sha, write_json
from table_readout import check
from tatr_ocr.fusion import fuse
from tatr_ocr.inputs import resolve_images, validate_stems


def model_predictions(model_dir, samples, threads):
    import torch
    from transformers import AutoImageProcessor, TableTransformerForObjectDetection

    torch.set_num_threads(threads)
    processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True, use_fast=False)
    model = TableTransformerForObjectDetection.from_pretrained(
        model_dir, local_files_only=True, use_pretrained_backbone=False).eval()
    for sample in samples:
        with Image.open(sample["image"]) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
        check(torch.isfinite(outputs.logits).all() and torch.isfinite(outputs.pred_boxes).all(), sample["id"])
        pred = processor.post_process_object_detection(
            outputs, threshold=.5, target_sizes=[(image.height, image.width)])[0]
        objects = [{"label": model.config.id2label[int(label)], "score": float(score),
                    "bbox": list(map(float, box))} for label, score, box in
                   zip(pred["labels"], pred["scores"], pred["boxes"], strict=True)]
        yield objects, list(image.size), None


def cached_predictions(cache, samples):
    spec = read_json(cache / "predict-config.json")
    official = read_json(ROOT/"docs/ocr-preprocessing/config.json")["predict"]
    check(spec["manifest_sha256"] == sha(cache/"manifest.json"), "Wrong prediction manifest")
    check(all(spec[k] == official[k] for k in ("files", "threshold", "model_revision", "current_resize")),
          "Wrong TATR weights or config")
    for sample in samples:
        path = cache/"predictions"/(sample["id"]+".json")
        pred = read_json(path)
        check(pred["id"] == sample["id"] and not pred["current"].get("error"), path)
        yield pred["current"]["objects"], pred["image_size"], sha(path)


def prepare(args):
    root = args.out
    if args.validation_cache:
        # Only paths to JPEGs, IDs, indices and digests cross into the OCR job.
        samples = [{k: s[k] for k in ("id", "image", "image_sha256", "index")}
                   for s in validation(args.validation_cache)]
        iterator = cached_predictions(args.validation_cache, samples)
    else:
        files = resolve_images(args.images, args.image_dir)
        validate_stems(files)
        samples = [dict(index=i, id=f"{i:04d}-{p.stem}", image=str(p), image_sha256=sha(p))
                   for i, p in enumerate(files, 1)]
        iterator = model_predictions(args.model_dir, samples, args.threads)
    manifest = root / "images.json"
    if manifest.exists():
        check(read_json(manifest)["samples"] == samples, "Different inputs. Choose another output folder.")
    else:
        check(not root.exists() or not any(root.iterdir()), "Choose an empty output folder")
        write_json(manifest, {"samples": samples})
    hashes = {}
    for sample, (objects, size, source) in zip(samples, iterator, strict=True):
        name = sample["id"]
        check(sha(sample["image"]) == sample["image_sha256"], name)
        # No input tokens, PDF words, or gold cell locations. The real assignment runs later.
        blank = fuse(objects, [], .5, features=("conflict",))
        geometry = [{k: cell[k] for k in ("bbox", "row_nums", "column_nums", "column header")}
                    for cell in blank["cells"]]
        dest = root/"structure"/(name+".json")
        data = dict(id=name, image_sha256=sample["image_sha256"], image_size=size, objects=objects,
                    prediction_sha256=source, geometry=geometry)
        if dest.exists():
            check(read_json(dest) == data, dest)
        else:
            write_json(dest, data)
        hashes[name] = sha(dest)
        if sample["index"] % 100 == 0:
            print("Predicted grids:", sample["index"], flush=True)
    write_json(root/"structure.json", hashes)
    return samples
