"""Prepare label-free upstream predictions for nine paired interventions."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from PIL import Image, ImageOps

from cell_ocr import table_digest
from run_benchmark import ROOT, WORDS_SHA256, emit, read_json, sha, verify_manifest, write_json
from .benchmark import check_config
from .candidate_fusion import combine
from .fusion import FEATURES, fuse


def check_local(record, sample, table):
    if (record["id"] != sample["id"] or record["image_sha256"] != sample["image_sha256"]
            or record["table_sha256"] != table_digest(table)):
        raise ValueError(f"Candidate inputs changed for {sample['id']}")


def prepare_sample(sample, *, raw, cells, chars, work):
    name = sample["id"]
    fn = name + ".json"
    paths = [raw / "predictions" / fn, raw / "ocr" / fn, cells / fn, chars / fn]
    hashes = [sha(p) for p in paths]
    dest = work / "inputs" / fn
    if dest.exists():
        saved = read_json(dest)
        check_config([saved["id"], saved["hashes"]], [name, hashes])
        return sha(dest)
    prediction, ocr, local, character = map(read_json, paths)
    if prediction["id"] != name or ocr["id"] != name:
        raise ValueError(f"Input ID mismatch for {name}")
    if prediction["current"].get("error") or ocr.get("error"):
        raise ValueError(f"Incomplete frozen predictions for {name}. No tables may be dropped.")
    with Image.open(sample["image"]) as source:
        image = ImageOps.exif_transpose(source)
        if not list(image.size) == prediction["image_size"] == ocr["image_size"]:
            raise ValueError(f"Coordinate mismatch for {name}")

        def first(features):
            return fuse(prediction["current"]["objects"], ocr["tokens"], .5,
                        image=image, features=features)

        full = first(FEATURES)
        check_local(local, sample, full)
        check_local(character, sample, combine(full, local["candidates"]))
        # A removed rule can change crops even when no text changes.
        variants = {}
        for feature in FEATURES:
            table = first(set(FEATURES) - {feature})
            if table["cells"] != full["cells"]:
                variants[feature] = table
    write_json(dest, {"id": name, "hashes": hashes, "full": full, "variants": variants})
    return sha(dest)


def prepare_inputs(raw, cells, chars, work, workers):
    paths = [Path(p).resolve() for p in (raw, cells, chars)]
    raw, cells, chars = paths
    if any(work.is_relative_to(p) or p.is_relative_to(work) for p in paths):
        raise ValueError("Choose a separate output directory for the cell ablation")
    manifest = verify_manifest(raw)
    samples = manifest["samples"]
    if not samples or any(s["index"] != i or Path(s["id"]).name != s["id"]
                          for i, s in enumerate(samples, 1)):
        raise ValueError("Invalid manifest order or IDs")
    provenance = read_json(raw / "words-provenance.json")
    check_config(provenance["archive_sha256"], WORDS_SHA256)
    check_config(set(provenance["files"]), {s["id"] for s in samples})
    digest = sha(raw / "manifest.json")
    pred, ocr, cell, char = [read_json(p) for p in (
        raw / "predict-config.json", raw / "ocr-config.json", cells / "config.json", chars / "config.json")]
    for stage in (pred, ocr, cell, char):
        check_config(stage["manifest_sha256"], digest)
    check_config((pred["threshold"], ocr["scale"], cell["model_sha256"]),
                 (.5, 2., char["model_sha256"]))
    check_config(cell["worker_sha256"], sha(ROOT / "cell_ocr.py"))
    check_config(cell["crop_sha256"], sha(ROOT / "tatr_ocr/cell_crop.py"))
    for f, expected in char["source_sha256"].items():
        check_config(sha(ROOT / f), expected)
    modules = ("fusion", "assignment", "boundary", "text_processing", "conflict", "candidate_fusion",
               "context_consistency", "ablation_inputs")
    stamp = {"manifest_sha256": digest, "split": manifest["split"], "seed": manifest["seed"],
             "count": len(samples), "cell": cell, "character": char,
             "words_sha256": sha(raw / "words-provenance.json"),
             "source_sha256": {k: sha(ROOT / "tatr_ocr" / (k + ".py")) for k in modules}}
    path = work / "inputs-config.json"
    if path.exists():
        check_config(read_json(path), stamp)
    elif work.exists() and any(work.iterdir()):
        raise ValueError("Choose an empty output folder or a matching ablation run")
    else:
        write_json(path, stamp)
    action = partial(prepare_sample, raw=raw, cells=cells, chars=chars, work=work)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        signatures = {}
        for i, (s, fingerprint) in enumerate(zip(samples, pool.map(action, samples), strict=True), 1):
            signatures[s["id"]] = fingerprint
            if i % 100 == 0 or i == len(samples):
                emit(f"Frozen prediction checks {i}/{len(samples)}")
    # Only expose image IDs, locations and fingerprints to the OCR worker.
    selection = [{**{k: s[k] for k in ("id", "image", "image_sha256")}, "inputs_sha256": signatures[s["id"]]}
                 for s in samples]
    listing = work / "selection.json"
    if listing.exists():
        check_config(read_json(listing), selection)
    else:
        write_json(listing, selection)
    return samples
