"""Measure candidate coverage on previously near-correct tables, after scoring."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from review_character_changes import _span
from run_benchmark import read_json, sha
from run_character_benchmark import edit_distance
from tatr_ocr.benchmark import check_config, ground_truth
from tatr_ocr.character_fusion import _paths
from tatr_ocr.multiscale import VIEWS


def coverage(table, rows, truth):
    expected = {_span(c): c["cell_text"] for c in truth}
    candidates = {row["index"]: row["lines"] for row in rows}
    before = after = outside = absent = 0
    for i, cell in enumerate(table["cells"]):
        target = expected[_span(cell)]
        text = cell["text"]
        old = cell.get("character_review", {}).get("before", text)
        after += edit_distance(text, target)
        if old == target:
            continue
        before += edit_distance(old, target)
        prior = cell.get("second_pass", {})
        if target in (prior.get("original"), prior.get("local"), prior.get("proposed")):
            continue
        if i not in candidates:
            outside += 1
        elif not any(target in _paths(candidates[i], view, False) for view in VIEWS):
            absent += 1
    return before, after, outside, absent


def audit(cache, results, candidates):
    config = read_json(results / "config.json")
    check_config(sha(cache / "manifest.json"), config["character"]["manifest_sha256"])
    check_config(read_json(candidates / "config.json"), config["character"])
    rows = []
    counts = Counter()
    for sample in read_json(cache / "manifest.json")["samples"][:config["count"]]:
        name = sample["id"]
        filename = name + ".json"
        record = read_json(results / "records" / filename)
        data = record["cell_changes"]
        if data is None or not 1 <= data["edits_before"] <= 3:
            continue
        words, crops = cache / "words" / filename, candidates / filename
        check_config([sha(crops), sha(words), sha(sample["xml"])], record["input_sha256"][1:4])
        truth, _ = ground_truth(sample["xml"], read_json(words))
        table = read_json(results / "combined" / filename)["table"]
        before, after, outside, absent = coverage(table, read_json(crops)["rows"], truth)
        check_config([before, after], [data["edits_before"], data["edits_after"]])
        group = "outside" if outside else "absent" if absent else "covered"
        rows.append((sample["index"], name, before, after, outside, absent, group))
        counts[group] += 1
    with (results / "coverage.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "id", "edits_before", "edits_after", "outside_cells", "absent_cells", "group"])
        writer.writerows(rows)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "candidates", "results"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    print(audit(args.cache, args.results, args.candidates))
