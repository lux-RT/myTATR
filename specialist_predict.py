"""Produce image-only specialist readings without a reference or score argument."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from PIL import Image, ImageOps

from enhance_stages import checked
from run_benchmark import ROOT, read_json, sha, write_json
from specialist_fusion import resolve
from specialist_glyphs import Reader
from specialist_read import WEIGHTS
from specialist_strokes import update
import specialist_quotes
from table_readout import check

MODEL_FILES = ("fit.json", "terms.json", "glyph-reader.npz", "style.json", "quotes.json")
SOURCES = ("specialist_read.py", "specialist_corpus.py", "specialist_glyphs.py", "specialist_extract.py",
           "specialist_terms.py", "specialist_fit.py", "specialist_fusion.py", "specialist_predict.py",
           "specialist_style.py", "specialist_strokes.py", "specialist_quotes.py", "run_specialist.py")
BASE_FILES = ("structure", "enhanced", "assigned", "final")


def receipts(base, medium, out, model):
    samples = read_json(base/"images.json")["samples"]
    ids = {s["id"]: s["image_sha256"] for s in samples}
    check(ids and len(ids) == len(samples), "Repeated images")
    cfg = read_json(medium/"medium-config.json")
    check(cfg["weights"] == WEIGHTS and cfg["images"] == ids, "Medium input or weights changed")
    check(cfg["reader"] == sha(ROOT/"specialist_read.py"), "Medium reader changed")
    check(read_json(base/"readout-config.json")["images"] == ids, "Small input changed")
    fit, terms = read_json(model/"fit.json"), read_json(model/"terms.json")
    check(fit["corpus"]["split"] == "train" and fit["corpus"]["ids_sha256"] == terms["corpus"],
          "Model provenance mismatch")
    check(fit["model_sha256"] == sha(model/"glyph-reader.npz"), "Model file changed")
    style = read_json(model/"style.json")
    check(style["corpus"] == terms["corpus"] and style["reader"] == sha(ROOT/"specialist_style.py"),
          "Typesetting model changed")
    quotes = read_json(model/"quotes.json")
    check(quotes["corpus"] == terms["corpus"] and quotes["reader"] == sha(ROOT/"specialist_quotes.py"),
          "Apostrophe model changed")
    files = {k: base/(k+".json") for k in BASE_FILES}
    files["medium"] = medium/"medium.json"
    hashes = {k: read_json(p) for k, p in files.items()}
    check(all(set(h) == set(ids) for h in hashes.values()), "Missing image output")
    stamp = dict(weights=WEIGHTS, provider=cfg["provider"], medium_config=sha(medium/"medium-config.json"),
                 model={f: sha(model/f) for f in MODEL_FILES}, inputs={k: sha(v) for k, v in files.items()},
                 scripts={f: sha(ROOT/f) for f in SOURCES}, images=len(ids))
    record = out/"specialist.json"
    if record.exists():
        check(read_json(record) == stamp, "Use a fresh prediction directory")
    else:
        check(not (out/"resolved").exists() and not (out/"result").exists(), "Missing job stamp")
        write_json(record, stamp)
    return [(s, {p: rows[s["id"]] for p, rows in hashes.items()}) for s in samples]


def initialize(model):
    import cv2
    cv2.setNumThreads(1)
    global GLYPHS, TERMS, STYLE, QUOTES
    GLYPHS = Reader(model/"glyph-reader.npz")
    TERMS = read_json(model/"terms.json")["terms"]
    STYLE = read_json(model/"style.json")["entries"]
    QUOTES = specialist_quotes.load(model/"quotes.json")


def infer(task, *, base, medium, out):
    sample, hashes = task
    name = sample["id"]
    target = out/"resolved"/(name+".json")
    sources = {p: hashes[p] for p in ("structure", "enhanced", "medium")}
    check(sha(sample["image"]) == sample["image_sha256"], name)
    if target.exists():
        payload = read_json(target)
        check(payload["id"] == name and payload["parents"] == sources, name)
    else:
        grid, small, other = [checked(medium if p == "medium" else base, p, name, digest)
                              for p, digest in sources.items()]
        with Image.open(sample["image"]) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        check(all(item["image_size"] == list(image.size) and item["image_sha256"] == sample["image_sha256"]
                  for item in (grid, small, other)), name)
        payload = resolve(image, grid["geometry"], small, other, GLYPHS, TERMS)
        peaks = {}
        if any("'" in token["text"] for token in payload["tokens"]):
            initial = checked(base, "readout", name, small["parents"]["readout"])
            peaks = {tuple(t["bbox"]): row["peaks"] for t, row in
                     zip(initial["tokens"], initial["lines"], strict=True)}
        update(payload, image, grid["geometry"], GLYPHS, STYLE, QUOTES, peaks)
        payload.update(id=name, parents=sources, image_sha256=sample["image_sha256"])
        write_json(target, payload)
    return name, sha(target)


def collect(out, stage, iterator, length):
    hashes = {}
    for i, (name, digest) in enumerate(iterator, 1):
        hashes[name] = digest
        if i == 1 or i == length or i % 100 == 0:
            print(stage, i, "/", length, flush=True)
    check(len(hashes) == length, stage)
    target = out/(stage+".json")
    if target.exists():
        check(read_json(target) == hashes, "Previously sealed predictions changed")
    else:
        write_json(target, hashes)


def run(base, medium, out, model, workers):
    tasks = receipts(base, medium, out, model)
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(model,)) as pool:
        fn = partial(infer, base=base, medium=medium, out=out)
        collect(out, "resolved", pool.map(fn, tasks), len(tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "medium", "out", "model"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
