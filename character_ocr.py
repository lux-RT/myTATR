"""Cache label-free, multiscale character candidates in the existing OCR environment."""
import argparse
from importlib.metadata import version
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from cell_ocr import table_digest
from run_benchmark import ROOT, read_json, sha, write_json
from tatr_ocr.character_ctc import decode
from tatr_ocr.multiscale import read_views


class CharacterReader:
    def __init__(self, model, threads):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        vocab = self.session.get_modelmeta().custom_metadata_map["character"].split("\n")
        self.alphabet = ["", *vocab, " "]

    def __call__(self, patches):
        import cv2

        cv2.setNumThreads(1)
        widths = [ceil(48*p.width/p.height) for p in patches]
        order = sorted(range(len(patches)), key=widths.__getitem__)
        results = [None] * len(order)
        for start in range(0, len(order), 6):
            batch = order[start:start+6]
            width = max(96, 16*ceil(widths[batch[-1]]/16))
            x = np.zeros((len(batch), 3, 48, width), dtype=np.float32)
            for k, i in enumerate(batch):
                src = cv2.resize(np.asarray(patches[i]), (widths[i], 48))
                x[k, :, :, :widths[i]] = src.astype(np.float32)/127.5 - 1.
            probs = self.session.run(None, {self.input: x})[0]
            for i, frames in zip(batch, probs, strict=True):
                results[i] = decode(frames, self.alphabet)
        return results


def configuration(manifest, model, threads, budget):
    sources = ["character_ocr.py", "tatr_ocr/cell_crop.py", "tatr_ocr/context_consistency.py",
               "tatr_ocr/character_ctc.py", "tatr_ocr/multiscale.py"]
    return {"model": model.name, "model_sha256": sha(model), "threads": threads, "budget": budget,
            "manifest_sha256": sha(manifest), "onnxruntime": version("onnxruntime"),
            "pillow": version("pillow"), "source_sha256": {f: sha(ROOT / f) for f in sources}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "tables", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--count", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--budget", type=int, default=16)
    args = parser.parse_args()
    data = read_json(args.manifest)["samples"]
    count = len(data)-args.start+1 if args.count is None else args.count
    if (args.start < 1 or count < 1 or args.start+count-1 > len(data)
            or not 1 <= args.threads <= 64 or args.budget <= 0):
        parser.error("Invalid manifest range, thread count or cell budget")
    if args.tables.resolve() == args.out.resolve():
        parser.error("Use a separate output directory")
    model = ROOT / "models/ocr-v6/PP-OCRv6_rec_small.onnx"
    config = configuration(args.manifest, model, args.threads, args.budget)
    stamp = args.out / "config.json"
    if stamp.exists():
        if read_json(stamp) != config:
            parser.error("Configuration changed. Use a new candidate directory.")
    elif args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose an empty candidate directory")
    else:
        write_json(stamp, config)
    reader = CharacterReader(model, args.threads)
    start = perf_counter()
    cells = 0
    samples = data[args.start-1:args.start-1+count]
    for j, sample in enumerate(samples, 1):
        name = sample["id"]
        if Path(name).name != name or name.casefold() == "config":
            raise ValueError("Invalid sample ID")
        filename = name + ".json"
        dest = args.out / filename
        table = read_json(args.tables / filename)["table"]
        info = {"id": name, "table_sha256": table_digest(table), "image_sha256": sha(sample["image"])}
        if info["image_sha256"] != sample["image_sha256"]:
            raise ValueError("Image changed: " + name)
        if dest.is_file():
            saved = read_json(dest)
            if any(saved[key] != value for key, value in info.items()):
                raise ValueError("Stale OCR candidates for " + name)
            continue
        tick = perf_counter()
        with Image.open(sample["image"]) as raw:
            rows = read_views(ImageOps.exif_transpose(raw), table, reader, args.budget)
        write_json(dest, dict(info, rows=rows, seconds=perf_counter()-tick))
        cells += len(rows)
        if j == 1 or j % 25 == 0 or j == count:
            print(f"Characters {j}/{count}: {cells} cells in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
