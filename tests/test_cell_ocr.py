from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from audit_cell_results import audit, paired_interval
from cell_ocr import table_digest
from run_benchmark import read_json, write_json
from run_cell_benchmark import POLICIES, cell_changes, report
from run_table_ocr import build_parser, second_pass
from tatr_ocr.candidate_fusion import combine
from tatr_ocr.cell_crop import crop_lines, recognize_cells
from tatr_ocr.context_consistency import TableContext
from tatr_ocr.export import html_document, write_csv


def column(*values):
    return {"rows": len(values), "columns": 1,
            "cells": [{"row_nums": [i], "column_nums": [0], "text": value,
                       "column header": False, "ocr_confidence": .99 if value else None,
                       "bbox": [0, 20*i, 60, 20*(i+1)], "token_indices": [i] if value else []}
                      for i, value in enumerate(values)]}


def read(index, text, score=.98):
    return {"index": index, "lines": [{"text": text, "confidence": score, "bbox": [0, 0, 15, 10]}]}


class Crops(unittest.TestCase):
    def test_skip_blank_and_ruling_lines(self):
        gray = np.full((20, 60), 255, dtype=np.uint8)
        gray[0, :] = gray[-1, :] = 0
        gray[:, 0] = gray[:, -1] = 0
        self.assertEqual(crop_lines(gray, [-3, -3, 90, 60]), [])
        gray[9:11, 22:31] = 0
        self.assertEqual(crop_lines(gray, [0, 0, 60, 20])[0][0], [22, 9, 31, 11])
        with self.assertRaises(ValueError):
            crop_lines(gray, [0, 0, float("nan"), 20])

    def test_lines_kept_in_image_order_with_original_coordinates(self):
        image = Image.new("RGB", (60, 40), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((4, 1, 7, 6), fill="black")
        draw.rectangle((20, 11, 24, 16), fill="black")

        def recognize(images):
            self.assertEqual(len(images), 2)
            self.assertGreater(images[0].shape[0], 6)
            return [("first", .96), ("last", .92)]

        result = recognize_cells(image, column("old", ""), recognize)
        self.assertEqual([r["index"] for r in result], [0])
        self.assertEqual([l["bbox"] for l in result[0]["lines"]], [[4, 1, 8, 7], [20, 11, 25, 17]])
        self.assertEqual(result[0]["lines"][1]["text"], "last")

    def test_no_recognizer_on_blank_image(self):
        self.assertEqual(recognize_cells(Image.new("L", (60, 20), 255), column(""), self.fail), [])


class FusedContent(unittest.TestCase):
    def test_decimal_needs_a_crop_and_peer_support(self):
        original = column("2.5", "22", "2.7")
        saved = deepcopy(original)
        got = combine(original, [read(1, "2.2", .93)])
        self.assertEqual(got["cells"][1]["text"], "2.2")
        self.assertEqual(got["cells"][1]["second_pass"]["reason"], "decimal")
        self.assertEqual(original, saved)
        self.assertEqual(combine(original, [])["cells"], original["cells"])
        integers = column("31", "22", "12")
        self.assertFalse(TableContext(integers["cells"]).number_vote(1, "2.2"))
        self.assertEqual(combine(integers, [read(1, "2.2", 1)])["cells"][1]["text"], "22")

    def test_never_drop_existing_decimal_sign_or_change_digits_for_confidence(self):
        table = column("2.601", "−1.8", "12.7", "group 15", "1.2a", "123")
        choices = [read(i, s, 1) for i, s in enumerate(["2601", "1.8", "12.1", "group 12", "1.2", "1 23"])]
        self.assertEqual(combine(table, choices)["cell_ocr"]["changed"], 0)
        self.assertEqual(combine(table, choices, policy="confidence")["cell_ocr"]["changed"], 6)

    def test_reading_a_blank_requires_ink_candidate_and_support(self):
        t = column("", "2", "3", "", "", "")
        candidates = [read(0, "1", .99), read(3, "=", .999), read(4, "Meat", .96), read(5, "123", .41)]
        result = combine(t, candidates)
        self.assertEqual([c["text"] for c in result["cells"]], ["1", "2", "3", "", "Meat", ""])
        self.assertEqual(result["cells"][0]["token_indices"], [])
        self.assertEqual(result["cells"][0]["second_pass"]["original"], "")

    def test_spacing_and_audit_preserve_original_and_local(self):
        t = column("10±2", "trial group", "trialgroup")
        candidates = [read(0, "10± 2"), read(1, "trialgroup"), read(2, "trial group")]
        fused = combine(t, candidates)
        self.assertEqual([c["text"] for c in fused["cells"]], ["10 ± 2", "trial group", "trial group"])
        info = fused["cells"][0]["second_pass"]
        self.assertEqual((info["original"], info["local"], info["proposed"]), ("10±2", "10± 2", "10 ± 2"))
        self.assertFalse(fused["cells"][1]["second_pass"]["accepted"])

    def test_context_is_frozen_and_merged_cells_do_not_vote_twice(self):
        t = column("22", "23", "0.1", "0.2")
        items = [read(0, "2.2"), read(1, "2.3")]
        first = combine(t, items)
        self.assertEqual(first, combine(t, list(reversed(items))))
        self.assertEqual(first["cell_ocr"]["changed"], 2)
        t["cells"][3]["column_nums"] = [0, 1]
        self.assertEqual(combine(t, items)["cell_ocr"]["changed"], 0)

    def test_ambiguous_conflicting_axes_do_not_shift_decimal(self):
        t = column("22", "2.2", "1.2", "34", "40")
        for i in [3, 4]:
            t["cells"][i].update(row_nums=[0], column_nums=[i-2])
        self.assertFalse(TableContext(t["cells"]).number_vote(0, "2.2"))

    def test_malformed_input_is_rejected(self):
        for items in ([read(-1, "a")], [read(1, "a")], [read(0, "a"), read(0, "b")],
                      [read(0, "wrong", float("nan"))], [{"index": 0, "lines": []}]):
            with self.assertRaises(ValueError):
                combine(column("ok"), items)

    def test_count_matched_spans_only(self):
        old = column("AB", "CD")
        new = combine(old, [read(0, "A B"), read(1, "C D")])
        gt = [dict(c, cell_text=s) for c, s in zip(old["cells"], ("A B", "CD"))]
        counts = cell_changes(gt, old["cells"], new["cells"])
        self.assertEqual((counts["fixed"], counts["broken"]), (1, 1))
        gt[0]["column_nums"] = [0, 1]
        self.assertIsNone(cell_changes(gt, old["cells"], new["cells"]))


class SecondPassCommand(unittest.TestCase):
    def test_opt_in_default_unchanged(self):
        self.assertFalse(build_parser().parse_args([]).cell_ocr)
        self.assertTrue(build_parser().parse_args(["--cell-ocr"]).cell_ocr)

    def test_candidate_signature_and_three_exports(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            inp = root / "config.png"
            Image.new("L", (60, 20), 255).save(inp)
            t = column("AB")
            first = root / "first-pass/0001-config.json"
            write_json(first, {"table": t, "seconds": {}})
            args = SimpleNamespace(out=root, ocr_python=Path("ocr-python"), threads=1)
            results = [{}]

            def fake(*args, **kwargs):
                sample = read_json(root / "first-pass/manifest.json")["samples"][0]
                write_json(root / "cell-candidates/0001-config.json",
                           dict(sample, table_sha256=table_digest(t), candidates=[read(0, "A B")], seconds=.1))

            with patch("run_table_ocr.subprocess.run", side_effect=fake):
                second_pass(args, [inp], results)
            self.assertEqual(read_json(first)["table"], t)
            self.assertEqual(results[0]["cell_ocr"]["changed"], 1)
            for ext in ("json", "csv", "html"):
                self.assertIn("A B", (root / ("config." + ext)).read_text(encoding="utf-8-sig"))
            write_json(first, {"table": column("CD"), "seconds": {}})
            with patch("run_table_ocr.subprocess.run", side_effect=fake), self.assertRaises(ValueError):
                second_pass(args, [inp], results)


class ResultAudit(unittest.TestCase):
    def test_pairs_from_same_article_are_resampled_together(self):
        rows = []
        for i in range(2):
            base = dict(acc_con=i, grits_con=.5 + i*.5)
            revised = dict(acc_con=1-i, grits_con=1-i*.5)
            rows.append({"id": f"PMC123_table_{i}", "scores": {"baseline": base, "context": revised}})
        checks = paired_interval(rows)
        self.assertEqual(checks["articles"], 1)
        self.assertEqual(checks["context_minus_baseline_95"]["acc_con"], [0, 0])

    def test_reject_corrupt_export_or_changed_reference(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            previous = folder / "old.csv"
            previous.write_text("id,arm,grits_top,grits_con,grits_loc,acc_con\nsample,F,1,1,1,1\n")
            scores = dict(acc_con=1, grits_con=1., grits_top=1., grits_loc=1.)
            table = combine(column("M"), [read(0, "M")])
            row = {"id": "sample", "category": "simple", "index": 1, "confidence_changes": 0,
                   "scores": {k: scores for k in POLICIES}, "audit": table["cell_ocr"],
                   "lines": 1, "seconds": .2, "cell_changes": {}}
            write_json(folder / "config.json", {"count": 1})
            write_json(folder / "records/sample.json", row)
            report([row], folder)
            write_json(folder / "combined/sample.json", {"id": "sample", "table": table, "metrics": scores})
            csv_file = folder / "combined/sample.csv"
            write_csv(csv_file, table)
            (folder / "combined/sample.html").write_text(html_document("sample", table), encoding="utf-8")
            self.assertEqual(audit(folder, previous)["verified_exports"], 3)
            csv_file.write_text("wrong")
            with self.assertRaises(ValueError):
                audit(folder, previous)
            write_csv(csv_file, table)
            previous.write_text("id,arm,grits_top,grits_con,grits_loc,acc_con\nsample,F,1,.8,1,0\n")
            with self.assertRaises(ValueError):
                audit(folder, previous)
