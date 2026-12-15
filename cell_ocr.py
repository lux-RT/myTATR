"""Second pass in the pinned RapidOCR environment, using predicted cell boxes."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps

from run_benchmark import ROOT, read_json, sha, write_json
from tatr_ocr.cell_crop import recognize_cells


def table_digest(table):
    return sha256(json.dumps(table, sort_keys=True, allow_nan=False).encode()).hexdigest()


def recognizer(threads):
    import cv2
    from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR
    from rapidocr.ch_ppocr_rec.typings import TextRecInput

    cv2.setNumThreads(1)
    engine = RapidOCR(params={
        "Global.model_root_dir": str(ROOT / "models" / "ocr-v6"),
        "Global.use_det": False, "Global.use_cls": False, "Global.use_rec": True,
        "Rec.engine_type": EngineType.ONNXRUNTIME, "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.model_type": ModelType.SMALL, "Rec.lang_type": "ch",
        "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "EngineConfig.onnxruntime.use_cuda": False, "EngineConfig.onnxruntime.use_dml": False,
    })
    # Pinned RapidOCR lazily initializes the same recognition head as ocr_worker.
    # Detection/rotation would discard many small, already segmented lines.
    rec = engine._load_rec_model()
    rec.rec_image_shape = [3, 48, 160]  # minimum padded width; long lines expand

    def run(images):
        result = rec(TextRecInput(img=images))
        return zip(result.txts, result.scores, strict=True)

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "tables", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--count", type=int)
    parser.add_argument("--start", type=int, default=1, help="one-based first manifest index")
    args = parser.parse_args()
    samples = read_json(args.manifest)["samples"]
    if not 1 <= args.start <= len(samples) or not 1 <= args.threads <= 64:
        parser.error("invalid start index or thread count")
    if args.count is not None and not 1 <= args.count <= len(samples)-args.start+1:
        parser.error("invalid sample count")
    if args.out.resolve() == args.tables.resolve():
        parser.error("candidates require a separate directory")
    run = recognizer(args.threads)
    config = {"model": "PP-OCRv6_rec_small.onnx", "rapidocr": version("rapidocr"),
              "onnxruntime": version("onnxruntime"), "threads": args.threads,
              "manifest_sha256": sha(args.manifest), "worker_sha256": sha(__file__),
              "crop_sha256": sha(ROOT / "tatr_ocr/cell_crop.py")}
    config["model_sha256"] = sha(ROOT / "models/ocr-v6" / config["model"])
    stamp = args.out / "config.json"
    if stamp.exists():
        if read_json(stamp) != config:
            raise ValueError("Candidate configuration differs; choose a fresh directory")
    elif args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Candidate directory must be empty on first use")
    else:
        write_json(stamp, config)
    chosen = samples[args.start-1:][:args.count]
    start = perf_counter()
    total = 0
    for number, sample in enumerate(chosen, 1):
        name = sample["id"]
        if Path(name).name != name:
            raise ValueError("Invalid sample ID")
        image_path = Path(sample["image"])
        table = read_json(args.tables / (name + ".json"))["table"]
        dest = args.out / (name + ".json")
        info = {"id": name, "image_sha256": sha(image_path), "table_sha256": table_digest(table)}
        if info["image_sha256"] != sample["image_sha256"]:
            raise ValueError("Changed image " + name)
        if dest.exists():
            saved = read_json(dest)
            if not all(saved[k] == v for k, v in info.items()):
                raise ValueError("Stale candidate cache " + name)
            continue
        tick = perf_counter()
        with Image.open(image_path) as raw:
            candidates = recognize_cells(ImageOps.exif_transpose(raw), table, run)
        elapsed = perf_counter()-tick
        write_json(dest, dict(info, candidates=candidates, seconds=elapsed))
        total += sum(len(c["lines"]) for c in candidates)
        if number == 1 or number % 10 == 0 or number == len(chosen):
            print(f"Cell OCR {number}/{len(chosen)}: {total} lines in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
