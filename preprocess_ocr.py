"""First-stage image ablations in the project's locked OCR environment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from run_benchmark import ROOT, emit, read_json, sha, write_json
from tatr_ocr.ocr_adapter import normalize_result

MANIFEST = ROOT / "docs/cell-ablation/validation-manifest.json"
BASE = "x2"
DIRECT = ("native", "x3", "sharp", "clahe", "strips")
ARMS = (BASE, *DIRECT, "adaptive")


def validation(cache):
    """Match the public list by position, identity and hashes, never machine paths."""
    frozen = read_json(MANIFEST)
    manifest = read_json(cache / "manifest.json")
    samples = manifest["samples"]
    if (manifest["split"], manifest["seed"], len(samples)) != ("val", 20261215, 1000):
        raise ValueError("Expected the independent 1,000-table validation cache")
    for a, b in zip(samples, frozen["samples"], strict=True):
        if any(a[k] != b[k] for k in ("index", "id", "image_sha256", "xml_sha256")):
            raise ValueError("Validation list changed")
    return samples


def engine_config(threads):
    from rapidocr import EngineType, ModelType, OCRVersion

    return {
        "Global.model_root_dir": str(ROOT / "models/ocr-v6"),
        "Global.use_det": True, "Global.use_cls": False, "Global.use_rec": True,
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV6, "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_type": ModelType.SMALL, "Rec.model_type": ModelType.SMALL,
        "Det.lang_type": "ch", "Rec.lang_type": "ch",
        "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "EngineConfig.onnxruntime.use_cuda": False,
        "EngineConfig.onnxruntime.use_dml": False,
    }


def transform(rgb, arm):
    """Change only the image supplied to whole-table OCR."""
    import cv2

    if arm == "native":
        return rgb
    if arm not in (BASE, *DIRECT):
        raise ValueError(arm)
    scale = 3 if arm == "x3" else 2
    view = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if arm == "sharp":
        view = cv2.addWeighted(view, 1.5, cv2.GaussianBlur(view, (0, 0), 1.), -.5, 0)
    if arm == "clahe":
        ycc = cv2.cvtColor(view, cv2.COLOR_RGB2YCrCb)
        ycc[:, :, 0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(ycc[:, :, 0])
        view = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    return view


def regions(height, arm):
    """Input crop and half-open ownership band, both in source pixels."""
    if arm == "strips" and height > 320:
        mid = height // 2
        return [(0, mid+32, 0, mid), (mid-32, height, mid, height)]
    return [(0, height, 0, height)]


def recognize(rgb, arm, engine):
    h, w = rgb.shape[:2]
    tokens = []
    for top, bottom, start, end in regions(h, arm):
        view = transform(rgb[top:bottom], arm)
        result = engine(view[:, :, ::-1].copy(), use_cls=False)
        factors = (view.shape[1]/w, view.shape[0]/(bottom-top))
        for token in normalize_result(result, factors):
            x, y, r, b = token["bbox"]
            if not start <= top+(y+b)/2 < end:
                continue
            if arm == "strips" and h > 320:
                token.update(bbox=[x, y+top, r, b+top], line_num=len(tokens))
            tokens.append(token)
    return tokens


def adaptive_arm(rgb):
    """Use median text-like connected-component height, never predictions or labels."""
    import cv2

    ink = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 170).astype("uint8")
    stats = cv2.connectedComponentsWithStats(ink, connectivity=8)[2][1:]
    width, height, area = stats[:, 2:].T
    heights = height[(height >= 4) & (height <= 40) & (width >= 2)
                     & (width <= 2*height) & (area >= 6)]
    if len(heights) < 12:
        return BASE
    size = np.median(heights)
    return "native" if size >= 9 else "x3" if size <= 6 else BASE


def config(cache):
    old = read_json(cache / "ocr-config.json")
    if (old["manifest_sha256"] != sha(cache / "manifest.json") or old["scale"] != 2
            or old["worker_sha256"] != sha(ROOT / "ocr_worker.py")
            or old["adapter_sha256"] != sha(ROOT / "tatr_ocr/ocr_adapter.py")
            or any(sha(ROOT / "models/ocr-v6" / k) != v for k, v in old["models"].items())):
        raise ValueError("OCR settings, source, model or manifest mismatch")
    versions = {p: version(p) for p in ("rapidocr", "onnxruntime", "numpy", "pillow", "opencv-python-headless")}
    metadata = read_json(cache / "ocr-metadata.json")
    if (versions["rapidocr"] != metadata["version"] or versions["onnxruntime"] != metadata["onnxruntime_version"]
            or metadata["model_tier"] != "small" or metadata["model_family"] != "PP-OCRv6"):
        raise ValueError("Unexpected OCR runtime")
    return {"arms": list(ARMS), "versions": versions, "worker_sha256": sha(__file__),
            "public_manifest": sha(MANIFEST), "ocr": old}


def initialize(threads):
    import cv2
    from rapidocr import RapidOCR

    global ENGINE
    cv2.setNumThreads(threads)
    ENGINE = RapidOCR(params=engine_config(threads))


def run_image(job):
    sample, cache, out, arm = job
    name = sample["id"]
    path = Path(sample["image"])
    dest = out / "raw" / arm / (name + ".json")
    if sha(path) != sample["image_sha256"]:
        raise ValueError("Changed image " + name)
    if dest.exists():
        old = read_json(dest)
        if (old["id"], old["arm"], old["image_sha256"]) != (name, arm, sample["image_sha256"]):
            raise ValueError("Stale output " + str(dest))
        return
    with Image.open(path) as src:
        rgb = np.asarray(ImageOps.exif_transpose(src).convert("RGB"))
    size = [rgb.shape[1], rgb.shape[0]]
    start = perf_counter()
    source = arm
    if arm == "adaptive":
        source = adaptive_arm(rgb)
    elif arm == "strips" and len(regions(size[1], arm)) == 1:
        source = BASE
    if source == BASE:
        baseline = read_json(cache / "ocr" / (name + ".json"))
        if baseline["error"] or baseline["id"] != name or baseline["image_size"] != size:
            raise ValueError("Invalid baseline " + name)
        tokens = baseline["tokens"]
        if arm == BASE and sample["index"] in (1, 251, 501, 751, 1000):
            if recognize(rgb, BASE, ENGINE) != tokens:
                raise ValueError("Original OCR replay differs for " + name)
    elif source != arm:
        tokens = read_json(out / "raw" / source / (name + ".json"))["tokens"]
    else:
        tokens = recognize(rgb, arm, ENGINE)
    write_json(dest, {"id": name, "image_sha256": sample["image_sha256"], "image_size": size,
                      "arm": arm, "source": source, "tokens": tokens,
                      "elapsed": round(perf_counter()-start, 5) if source == arm != BASE else None})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = p.parse_args()
    samples = validation(args.cache)
    settings = config(args.cache)
    stamp = args.out / "raw-config.json"
    if stamp.exists():
        if read_json(stamp) != settings:
            raise ValueError("Incompatible raw cache. Choose a new output directory.")
    else:
        if args.out.exists() and any(args.out.iterdir()):
            raise ValueError("Expected an empty output directory")
        write_json(stamp, settings)
    with ProcessPoolExecutor(args.workers, initializer=initialize,
                             initargs=(settings["ocr"]["threads"],)) as pool:
        for arm in args.arms:
            tick = perf_counter()
            tasks = ((s, args.cache, args.out, arm) for s in samples)
            for i, _ in enumerate(pool.map(run_image, tasks), 1):
                if i == 1 or i % 25 == 0:
                    emit(f"{arm} {i}/{len(samples)} in {perf_counter()-tick:.1f}s")
            write_json(args.out / "raw" / (arm + ".json"),
                       {s["id"]: sha(args.out / "raw" / arm / (s["id"] + ".json")) for s in samples})


if __name__ == "__main__":
    main()
