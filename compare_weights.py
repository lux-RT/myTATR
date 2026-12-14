"""Compare a predeclared assignment weight grid on a validation prefix only."""
import argparse
import json
from pathlib import Path

from PIL import Image

from run_benchmark import read_json, sha, verify_manifest
from tatr_ocr.benchmark import current_cells, ground_truth, score_cells
from tatr_ocr.fusion import fuse

# Each vector is coverage, inclusion, proximity and alignment. Prefer the
# original proposal on exact ties. Only alignment vs. coverage varies.
WEIGHTS = ((.45, .1, .1, .35), (.55, .1, .1, .25), (.35, .1, .1, .45))


def compare(cache, count):
    manifest = read_json(cache / "manifest.json")
    if manifest["split"] != "val":
        raise ValueError("Use validation data only for rule selection")
    if not 0 < count <= manifest["count"]:
        raise ValueError("Invalid validation prefix size")
    samples = verify_manifest(cache)["samples"][:count]
    words = read_json(cache / "words-provenance.json")["files"]
    changed = []
    for sample in samples:
        name = sample["id"]
        inputs = [cache / part / (name + ".json") for part in ("predictions", "ocr", "words")]
        pred, ocr = map(read_json, inputs[:2])
        if pred["id"] != name or ocr["id"] != name or words[name] != sha(inputs[2]):
            raise ValueError(f"Inconsistent validation inputs for {name}")
        if pred["current"].get("error") or ocr.get("error"):
            raise ValueError(f"Failed inference for {name}")
        with Image.open(sample["image"]) as image:
            if not (list(image.size) == pred["image_size"] == ocr["image_size"]):
                raise ValueError(f"Image size mismatch for {name}")
            variants = [current_cells(fuse(pred["current"]["objects"], ocr["tokens"], image=image,
                                           features=("assignment",), weights=w)["cells"]) for w in WEIGHTS]
        # For identical predictions the paired difference is exactly zero.
        if any(cells != variants[0] for cells in variants[1:]):
            truth, _ = ground_truth(sample["xml"], read_json(inputs[2]))
            scores = [score_cells(truth, cells, reuse_grids=True) for cells in variants]
            changed.append({"id": name, "scores": scores})

    def delta(key, i):
        return sum(row["scores"][i][key] - row["scores"][0][key] for row in changed) / count

    rows = [{"weights": weights, "delta_grits_con": delta("grits_con", i),
             "delta_acc_con": delta("acc_con", i)} for i, weights in enumerate(WEIGHTS)]
    winner = max(rows, key=lambda r: (r["delta_grits_con"], r["delta_acc_con"]))
    return {"split": "val", "seed": manifest["seed"], "prefix_count": count,
            "manifest_sha256": sha(cache / "manifest.json"), "compared": rows,
            "selected": winner["weights"], "different_predictions": changed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--count", type=int, default=200)
    options = parser.parse_args()
    print(json.dumps(compare(options.cache, options.count), indent=2, allow_nan=False))
