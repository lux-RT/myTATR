"""Run the pinned detector/recognizer once, retaining CTC evidence before filtering."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image, ImageOps

from preprocess_ocr import engine_config
from run_benchmark import ROOT, emit, read_json, sha, write_json
from tatr_ocr.character_ctc import decode
from tatr_ocr.ocr_adapter import normalize_result


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


class Capture:
    """Tap the model probabilities in RapidOCR's sorted recognition batches."""
    def __init__(self, original):
        self.original = original
        self.lines = []

    def __call__(self, predictions, *args, **kwargs):
        result = self.original(predictions, *args, **kwargs)
        ratios = kwargs["wh_ratio_list"]
        for row, (text, _), ratio in zip(predictions, result[0], ratios, strict=True):
            info = decode(row, self.original.character)
            check(info["greedy"] == text.strip(), "CTC alphabet or decoder mismatch")
            # Offsets refer to the unpadded part of the recognition line.
            live = max(1., len(row) * ratio / kwargs["max_wh_ratio"])
            peaks, prev = [], 0
            for j, code in enumerate(row.argmax(axis=1).tolist()):
                if code and code != prev:
                    peaks.append([self.original.character[code], round((j+.5)/live, 5),
                                  round(float(row[j, code]), 6)])
                prev = code
            info["peaks"] = peaks
            info["steps"] = round(live, 5)
            self.lines.append(info)
        return result


def restore_order(crops, texts, ordered):
    order = np.argsort(np.array([c.shape[1]/float(c.shape[0]) for c in crops]))
    lines = [None]*len(order)
    for j, v in zip(order, ordered, strict=True):
        lines[j] = v
    check([t.strip() for t in texts] == [r["greedy"] for r in lines], "Mismatched crop order")
    return lines


class TableReader:
    def __init__(self, threads):
        import cv2
        from rapidocr import RapidOCR
        cv2.setNumThreads(threads)
        self.engine = RapidOCR(params=engine_config(threads))
        self.rec = self.engine._load_rec_model()
        self.cutoff = float(self.engine.text_score)

    def __call__(self, image):
        engine = self.engine
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        src = engine.load_img(bgr)
        img, ops = engine.preprocess_img(src)
        capture = Capture(self.rec.postprocess_op)
        self.rec.postprocess_op = capture
        try:
            det, cls, rec, crops = engine.run_ocr_steps(img, ops)
        finally:
            self.rec.postprocess_op = capture.original
        if rec.txts is None:
            check(det.boxes is None, "Recognition failed on detected boxes")
            return {"tokens": [], "lines": [], "low": []}
        info = restore_order(crops, rec.txts, capture.lines)
        nonempty = [line for t, line in zip(rec.txts, info, strict=True) if t.strip()]
        engine.text_score = 0.
        try:
            output = engine.build_final_output(src, det, cls, rec, crops, ops)
        finally:
            engine.text_score = self.cutoff
        tokens, lines, low = [], [], []
        for token, line in zip(normalize_result(output), nonempty, strict=True):
            if token["confidence"] < self.cutoff:
                low.append({"token": token, "evidence": line})
            else:
                token["line_num"] = len(tokens)
                tokens.append(token)
                lines.append(line)
        return {"tokens": tokens, "lines": lines, "low": low}


def settings(threads):
    files = ("table_readout.py", "preprocess_ocr.py", "tatr_ocr/character_ctc.py", "tatr_ocr/ocr_adapter.py")
    models = {k: sha(ROOT/"models/ocr-v6"/k) for k in
              ("PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_small.onnx")}
    expected = read_json(ROOT/"docs/ocr-preprocessing/config.json")["raw"]
    check(models == expected["ocr"]["models"], "Unexpected OCR weights")
    versions = {p: version(p) for p in expected["versions"]}
    check(versions == expected["versions"], "Install the pinned OCR environment")
    return {"threads": threads, "scale": 1, "versions": versions, "models": models,
            "scripts": {p: sha(ROOT/p) for p in files}}


def initialize(threads):
    global ENGINE
    ENGINE = TableReader(threads)


def process(sample, *, out):
    dest = out / "readout" / (sample["id"]+".json")
    fingerprint = sha(sample["image"])
    check(fingerprint == sample["image_sha256"], "Input changed")
    if dest.exists():
        result = read_json(dest)
        check(result["id"] == sample["id"] and result["image_sha256"] == fingerprint, dest)
    else:
        with Image.open(sample["image"]) as src:
            image = ImageOps.exif_transpose(src)
        result = ENGINE(image)
        result.update(id=sample["id"], image_size=list(image.size), image_sha256=fingerprint)
        write_json(dest, result)
    return len(result["tokens"])


def run(manifest, out, workers, threads):
    samples = read_json(manifest)["samples"]
    ids = [s["id"] for s in samples]
    check(len(ids) == len(set(ids)) and ids, "Nonunique job IDs")
    check(all(k and Path(k).name == k and k not in (".", "..") for k in ids), "Invalid file ID")
    config = settings(threads)
    config["images"] = {s["id"]: s["image_sha256"] for s in samples}
    path = out/"readout-config.json"
    if path.exists():
        check(read_json(path) == config, "Different readout settings or inputs")
    else:
        check(not (out/"readout").exists(), "Missing readout provenance")
        write_json(path, config)
    tick = monotonic()
    lines = 0
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(threads,)) as pool:
        for i, n in enumerate(pool.map(partial(process, out=out), samples), 1):
            lines += n
            if i in (1, len(samples)) or i % 25 == 0:
                emit(f"Read {i}/{len(samples)} tables, {lines} lines, {monotonic()-tick:.1f}s")
    write_json(out / "readout.json", {s: sha(out / "readout" / (s+".json")) for s in ids})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    run(**vars(p.parse_args()))
