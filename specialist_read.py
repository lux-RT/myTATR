"""Retain an independent PP-OCRv6 Medium reading of each table image."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from PIL import Image, ImageOps

from preprocess_ocr import engine_config
from run_benchmark import ROOT, read_json, sha, write_json
from table_readout import TableReader, check, settings

WEIGHTS = {"det": "92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2",
           "rec": "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b"}


class MediumReader(TableReader):
    def __init__(self, threads, directml=False):
        import cv2
        from rapidocr import ModelType, RapidOCR
        cv2.setNumThreads(1)
        params = engine_config(threads)
        if directml:
            import onnxruntime as ort
            check("DmlExecutionProvider" in ort.get_available_providers(), "Install onnxruntime-directml")
            params.update({"EngineConfig.onnxruntime.use_dml": True,
                           "EngineConfig.onnxruntime.enable_cpu_mem_arena": False})
        params.update({"Det.model_type": ModelType.MEDIUM, "Rec.model_type": ModelType.MEDIUM})
        self.engine = RapidOCR(params=params)
        self.rec = self.engine._load_rec_model()
        self.cutoff = float(self.engine.text_score)


def init(threads, directml):
    global reader
    reader = MediumReader(threads, directml)


def process(item, *, out, existing):
    name = item["id"]
    dest = out/"medium"/(name+".json")
    check(sha(item["image"]) == item["image_sha256"], name)
    if dest.exists():
        if name in existing:
            check(sha(dest) == existing[name], name)
        data = read_json(dest)
        check(data["id"] == name and data["image_sha256"] == item["image_sha256"], name)
    else:
        with Image.open(item["image"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        data = reader(image)
        data.update(id=name, image_size=list(image.size), image_sha256=item["image_sha256"])
        write_json(dest, data)
    return name, sha(dest), len(data["tokens"])


def run(manifest, out, workers, threads, directml=False):
    samples = read_json(manifest)["samples"]
    ids = [s["id"] for s in samples]
    check(ids and len(set(ids)) == len(ids) and all(i and Path(i).name == i for i in ids), "Bad ids")
    config = settings(threads)
    config["provider"] = "DmlExecutionProvider" if directml else "CPUExecutionProvider"
    if directml:
        config["directml_version"] = version("onnxruntime-directml")
        check(workers == 1, "Use one DirectML worker")
    for stage, expected in WEIGHTS.items():
        filename = f"PP-OCRv6_{stage}_medium.onnx"
        check(sha(ROOT/"models/ocr-v6"/filename) == expected, filename)
    config.update(weights=WEIGHTS, reader=sha(__file__), images={s["id"]: s["image_sha256"] for s in samples})
    fingerprint = out/"medium-config.json"
    if fingerprint.exists():
        check(read_json(fingerprint) == config, "Reader or images changed")
    else:
        check(not (out/"medium").exists(), "Missing configuration")
        write_json(fingerprint, config)
    receipt = out/"medium.json"
    prev = read_json(receipt) if receipt.exists() else {}
    results = {}
    start, total = monotonic(), 0
    with ProcessPoolExecutor(workers, initializer=init, initargs=(threads, directml)) as pool:
        fn = partial(process, out=out, existing=prev)
        for i, (name, digest, count) in enumerate(pool.map(fn, samples), 1):
            total += count
            results[name] = digest
            if i in (1, 5, len(ids)) or i % 20 == 0:
                print(f"Medium {i}/{len(ids)} ({total} boxes) {monotonic()-start:.1f}s", flush=True)
    check(not prev or results == prev, "Inconsistent output")
    write_json(receipt, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--directml", action="store_true")
    run(**vars(parser.parse_args()))
