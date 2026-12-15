from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from audit_character_coverage import coverage
from cell_ocr import table_digest
from review_character_changes import changes, write_review
from run_benchmark import read_json, sha, write_json
from run_character_benchmark import ARMS, compare_cells, edit_distance
from run_table_ocr import build_parser, character_pass
from tatr_ocr.character_ctc import character_paths, decode
from tatr_ocr.character_fusion import refine
from tatr_ocr.character_marks import point_candidates
from tatr_ocr.multiscale import enhanced, read_views


def column(*values):
    return {"rows": len(values), "columns": 1,
            "cells": [{"row_nums": [i], "column_nums": [0], "text": text,
                       "column header": False, "ocr_confidence": .95 if text else None,
                       "bbox": [0, 20*i, 40, 20*(i+1)]} for i, text in enumerate(values)]}


def view(*choices):
    return {"confidence": .96, "greedy": choices[0][0], "paths": list(choices)}


def candidate(i, text, other=None):
    prediction = view((text, 1.))
    return {"index": i, "lines": [{"bbox": [2, 2, 10, 8], "detail": prediction,
                                    "contrast": other or prediction}]}


class Decoding(unittest.TestCase):
    def test_repeated_tokens_need_blank(self):
        alphabet = ["", "1", "a"]
        paths = character_paths([[(1, 1.)], [(1, 1.)], [(0, 1.)], [(1, 1.)]], alphabet)
        self.assertEqual(paths, [["11", 1.]])
        self.assertEqual(character_paths([[(0, 1.)]], alphabet), [["", 1.]])

    def test_paths_against_exhaustive_ctc(self):
        steps = [[(0, .5), (1, .5)], [(0, .3), (1, .7)], [(0, .6), (1, .4)]]
        expected = {}
        for seq in product(*steps):
            s, prob, last = "", 1., None
            for code, weight in seq:
                if code and code != last:
                    s += "1"
                prob *= weight
                last = code
            expected[s] = expected.get(s, 0) + prob
        actual = dict(character_paths(steps, ["", "1"]))
        self.assertEqual(actual.keys(), expected.keys())
        for text in actual:
            self.assertAlmostEqual(actual[text], expected[text])

    def test_blank_winner_keeps_punctuation(self):
        probs = np.array([[0., 1., 0.], [.6, 0., .4], [0., 1., 0.]])
        result = decode(probs, ["", "2", "."])
        self.assertEqual(result["greedy"], "22")
        self.assertEqual(result["paths"], [["22", .6], ["2.2", .4]])
        self.assertEqual(result["frames"][0][1][1], [".", .4])
        with self.assertRaises(ValueError):
            decode(probs, ["", "2"])
        with self.assertRaises(ValueError):
            decode(np.array([[np.nan, .8]]), ["", "a"])

    def test_two_effective_scales_and_budget(self):
        image = Image.new("L", (40, 40), 255)
        ImageDraw.Draw(image).rectangle((4, 4, 25, 10), fill=0)
        rows = read_views(image, column("Test", ""), lambda patches: [p.size for p in patches], 1)
        self.assertEqual(len(rows), 1)
        line = rows[0]["lines"][0]
        self.assertEqual(line["bbox"], [4, 4, 26, 11])
        self.assertNotEqual(line["detail"][0]/line["detail"][1], line["contrast"][0]/line["contrast"][1])
        with self.assertRaises(ValueError):
            enhanced(image, "other")

    def test_decimal_needs_actual_ink_and_peers(self):
        table = column("234", "1.37", "5.41", "6.73", "3.21")
        image = Image.new("L", (40, 100), 255)
        draw = ImageDraw.Draw(image)
        for top in range(0, 100, 20):
            for left in (2, 11, 18):
                draw.rectangle((left, top+3, left+4, top+12), fill=0)
        self.assertEqual(point_candidates(image, table["cells"]), {})
        draw.rectangle((8, 11, 9, 12), fill=30)
        self.assertEqual(point_candidates(image, table["cells"]), {0: "2.34"})
        self.assertEqual(point_candidates(image, table["cells"][:3]), {})
        table["cells"][0]["column header"] = True
        self.assertEqual(point_candidates(image, table["cells"]), {})


class Protection(unittest.TestCase):
    def test_runner_up_agreement_and_unchanged_original(self):
        table = column("Group(A)")
        original = deepcopy(table)
        row = candidate(0, "Group (A)", view(("Group(A)", .7), ("Group (A)", .3)))
        result = refine(table, [row], {})
        self.assertEqual(result["cells"][0]["text"], "Group (A)")
        self.assertIsNone(result["cells"][0]["ocr_confidence"])
        self.assertEqual(refine(table, [row], {}, mode="greedy")["cells"], table["cells"])
        self.assertEqual(table, original)

    def test_aligned_bracket_with_other_ambiguity(self):
        table = column("Study [80)")
        row = candidate(0, "Study [80]", view(("Study [80)", .8), ("Study [8O]", .2)))
        result = refine(table, [row], {})
        self.assertEqual(result["cells"][0]["text"], "Study [80]")

    def test_same_operator_style_uses_frozen_votes(self):
        table = column("2 ± 3", "1 ± 4", "3 ± 5", "6±7")
        rows = [candidate(i, c["text"]) for i, c in enumerate(table["cells"][:3])]
        self.assertEqual(refine(table, rows[:2], {})["cells"][-1]["text"], "6±7")
        result = refine(table, rows, {})
        self.assertEqual(result["cells"][-1]["text"], "6 ± 7")
        self.assertEqual(result, refine(table, list(reversed(rows)), {}))

    def test_two_views_cannot_replace_digits_or_vital_symbols(self):
        table = column("2.39", "−4", "≥25", "5%", "9a", "pH", "ABC-2", "1234", "0.8", "3.1")
        guesses = ("239", "4", ">25", "5", "9°", "PH", "ABC- 2", "12 34", "0.9", "31")
        rows = [candidate(i, text) for i, text in enumerate(guesses)]
        for cell, guess in zip(table["cells"], guesses, strict=True):
            cell["second_pass"] = {"local": guess, "local_confidence": 1., "accepted": False}
        self.assertEqual(refine(table, rows, {})["cells"], table["cells"])

    def test_rollback_outside_crop_budget(self):
        table = column("<5", "8°", "XYZ", "a- b", "X I", "4.5")
        originals = ("≤5", "8b", "XyZ", "a-b", "", "45")
        for c, text in zip(table["cells"], originals, strict=True):
            c["second_pass"] = {"original": text, "accepted": True, "original_confidence": .9}
        new = refine(table, [], {})
        self.assertEqual([c["text"] for c in new["cells"]], [*originals[:-1], "4.5"])
        self.assertEqual(new["character_ocr"]["changed"], 5)
        self.assertEqual(new["cells"][0]["ocr_confidence"], .9)

    def test_no_partial_multiline_read(self):
        row = candidate(0, "Value (A)")
        row["lines"].extend(candidate(0, "")["lines"])
        self.assertEqual(refine(column("Value(A)"), [row], {})["cells"][0]["text"], "Value(A)")

    def test_reject_corrupt_cache(self):
        row = candidate(0, "ABC")
        with self.assertRaises(ValueError):
            refine(column("abc"), [row, row], {})
        with self.assertRaises(ValueError):
            refine(column("abc"), [candidate(1, "other")], {})
        row["lines"][0]["contrast"] = view(("bad", .1))
        with self.assertRaises(ValueError):
            refine(column("abc"), [row], {})


class Evaluation(unittest.TestCase):
    def test_coverage_distinguishes_absent_candidate_from_unselected_crop(self):
        base = column("X(2)", "100", "99")
        truth = [dict(c, cell_text=t) for c, t in zip(base["cells"], ("X (2)", "10.0", "9.9"))]
        rows = [candidate(0, "X (2)"), candidate(1, "100")]
        self.assertEqual(coverage(refine(base, rows, {}), rows, truth), (3, 2, 1, 1))

    def test_review_embeds_pixels_and_escapes_ocr(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "source.png"
            Image.new("L", (40, 20), 255).save(file)
            table = column("3.5")
            table["cells"][0]["character_review"] = {"before": "35", "reason": "point_pixels"}
            rows = changes(file, "<script>attack()", table, {((0,), (0,)): "35"}, benchmark=True)
            report = Path(tmp) / "out.html"
            counts = write_review(report, rows, benchmark=True)
            self.assertEqual((counts["all"], counts["number"], counts["broken"]), (1, 1, 1))
            html = report.read_text(encoding="utf-8")
            self.assertIn("data:image/png;base64,", html)
            self.assertNotIn("<script>attack()", html)
            self.assertIn("&lt;script&gt;attack()", html)

    def test_strict_cell_changes_exclude_different_spans(self):
        base = column("01.2", "X(Y)")
        truth = [dict(cell, cell_text=target) for cell, target in zip(base["cells"], ["01.2", "X (Y)"])]
        branches = {k: base for k in ARMS}
        branches["beam"] = refine(base, [candidate(1, "X (Y)")], {})
        counts = compare_cells(truth, branches)
        self.assertEqual((counts["edits_before"], counts["edits_after"], counts["beam_fixed"]), (1, 0, 1))
        self.assertEqual(edit_distance("−1.1", "-11"), 2)
        truth[1]["row_nums"] = [1, 2]
        self.assertIsNone(compare_cells(truth, branches))

    def test_opt_in_exports_and_provenance(self):
        self.assertFalse(build_parser().parse_args([]).character_ocr)
        self.assertTrue(build_parser().parse_args(["--character-ocr"]).character_ocr)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = SimpleNamespace(out=out, threads=1, ocr_python=Path("python"))
            file = out / "sample.png"
            Image.new("L", (40, 20), 255).save(file)
            sample = {"id": "0001-sample", "image": str(file), "image_sha256": sha(file)}
            write_json(out / "first-pass/manifest.json", {"samples": [sample]})
            base = column("A(B)")
            write_json(out / "sample.json", {"table": base, "seconds": {}})
            saved = out / "character-candidates/0001-sample.json"
            local = dict(sample, table_sha256=table_digest(base), seconds=.1, rows=[candidate(0, "A (B)")])
            write_json(saved, local)
            with patch("run_table_ocr.subprocess.run"):
                results = [{}]
                character_pass(args, results)
                self.assertEqual(results[0]["character_ocr"]["changed"], 1)
                self.assertEqual(read_json(out / "before-character/0001-sample.json")["table"], base)
                self.assertIn("A (B)", (out / "sample.csv").read_text(encoding="utf-8-sig"))
                self.assertIn("A (B)", (out / "sample.html").read_text(encoding="utf-8"))
                self.assertIn("A (B)", (saved.parent / "review.html").read_text(encoding="utf-8"))
                write_json(saved, dict(local, image_sha256="invalid"))
                with self.assertRaises(ValueError):
                    character_pass(args, [{}])


if __name__ == "__main__":
    unittest.main()
