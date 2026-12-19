"""Small deterministic checks without access to any reference files or models."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from enhance_cache import identical_views
from enhance_stages import checked
from run_benchmark import write_json, sha
from table_readout import Capture, restore_order
from tatr_ocr.constrained_text import _candidates, decide, interval, isolated_change
from tatr_ocr.context_consistency import TableContext
from tatr_ocr.glyph_templates import Glyph, Templates, components
from tatr_ocr.table_enhancer import enhance, provisional


def cell(i, text="", col=0):
    return {"row_nums": [i], "column_nums": [col], "text": text,
            "bbox": [col*40, i*20, col*40+40, i*20+20]}


def token(s, rect=(5, 4, 30, 16)):
    return dict(text=s, bbox=list(rect), confidence=.99, line_num=0, span_num=0, block_num=0)


def observation(s, paths=None):
    return dict(greedy=s, peaks=[[c, (i+.5)/len(s), .999] for i, c in enumerate(s)],
                paths=paths or [[s, 1.]], frames=[], steps=10)


def sample(*tokens):
    return dict(tokens=list(tokens), lines=[observation(t["text"]) for t in tokens], low=[])


def unexpected(_):
    raise AssertionError("Unexpected OCR call")


class Evidence(unittest.TestCase):
    def test_capture_uses_live_width_and_keeps_repeated_chars(self):
        class Head:
            character = ["blank", "A", "B"]

            def __call__(self, batch, **config):
                return [("AA", 1.)], None
        capture = Capture(Head())
        raw = np.eye(3)[[[1, 1, 0, 1, 0]]]
        capture(raw, wh_ratio_list=[4], max_wh_ratio=5)
        row, = capture.lines
        self.assertEqual(row["greedy"], "AA")
        self.assertEqual(row["steps"], 4)
        self.assertEqual(row["peaks"][-1], ["A", .875, 1.])

    def test_order_restored_and_mismatch_rejected(self):
        crops = [np.zeros((2, 10)), np.zeros((2, 4))]
        records = [observation("X"), observation("X Y")]
        self.assertEqual(restore_order(crops, ["X Y", "X"], records), records[::-1])
        with self.assertRaises(ValueError):
            restore_order(crops, ["X", "X Y"], records)

    def test_pruned_decimal_after_blank_frame_can_be_seen(self):
        line = observation("12")
        line["frames"] = [[4, [["blank", .8], [".", .2]]]]
        self.assertAlmostEqual(_candidates("12", line)["1.2"], .05)

    def test_edit_is_single_and_no_deletion(self):
        self.assertEqual(isolated_change("12", "1.2"), (1, "", "."))
        self.assertEqual(isolated_change("12", "12*"), (2, "", "*"))
        self.assertIsNone(isolated_change("12", "1"))
        self.assertIsNone(isolated_change("1.0", "2,0"))

    def test_templates_require_two_other_sources(self):
        patch = np.full((10, 6), 255, dtype="uint8")
        patch[1:9, 2:5] = 0
        glyphs = components(patch, [0, 0, 6, 10])
        bank = Templates()
        for i in (0, 1):
            bank.remember(i, token("5"), observation("5"), glyphs)
        self.assertEqual(bank.support(1, glyphs[0], "5"), 0)
        self.assertGreater(bank.support(2, glyphs[0], "5"), .95)

    def test_preserve_dates_identifiers_and_negative_signs(self):
        for s in ("-54", "2024-03-01", "HLA-1", "A12-20", "80-90A", "3-5=−2"):
            self.assertEqual(interval(s, None, None), s)
        self.assertEqual(interval("8 (3-10)", None, None), "8 (3–10)")
        self.assertEqual(interval("3-10%", None, None), "3–10%")
        self.assertEqual(interval("3-10", None, None), "3–10")

    def test_ctc_plus_format_alone_cannot_add_decimal_without_ink(self):
        ctx = TableContext([cell(0, "23"), cell(1, "5.6"), cell(2, "7.5")])
        line = observation("23", [["23", .61], ["2.3", .39]])
        def read(parts):
            return decide(0, token("23"), line, parts, ctx, 0, Templates())[0]
        digit = Glyph(.1, 6, 9, 0., 1., np.ones(1))
        foot = Glyph(.5, 2, 2, .78, 1., np.ones(1))
        self.assertEqual(read([digit, digit]), "23")
        self.assertEqual(read([digit, foot, digit]), "2.3")
        self.assertEqual(read([digit]*3), "23")

    def test_no_numeric_digit_substitution_from_peers(self):
        ctx = TableContext([cell(0, "3"), cell(1, "8"), cell(2, "8")])
        line = observation("3", [["3", .1], ["8", .9]])
        value = decide(0, token("3"), line, [Glyph(.5, 6, 10, 0., 1., np.ones(1))],
                       ctx, 0, Templates())
        self.assertEqual(value[0], "3")

    def test_ctc_tiebreaker_for_repeated_text_with_ink(self):
        ctx = TableContext([cell(0, "I"), cell(1, "l"), cell(2, "l")])
        line = observation("I", [["I", .51], ["l", .49]])
        result = decide(0, token("I"), line, [Glyph(.5, 6, 10, 0., 1., np.ones(1))],
                        ctx, 0, Templates())
        self.assertEqual(result[:2], ("l", "ctc_visual"))


class Recovery(unittest.TestCase):
    def test_rapidocr_outer_whitespace_does_not_break_alignment(self):
        raw = sample(token(" 95% CI "))
        raw["lines"][0] = observation("95% CI")
        out = enhance(Image.new("L", (40, 20), 255), [cell(0)], raw, unexpected)
        self.assertEqual(out["tokens"][0]["text"], " 95% CI ")

    def test_empty_and_outside_grid(self):
        pic = Image.new("L", (40, 40), 255)
        self.assertFalse(enhance(pic, [cell(0)], sample(), unexpected)["tokens"])
        outside = token("1-9", [1, 25, 25, 38])
        result = enhance(pic, [cell(0)], sample(outside), unexpected)
        self.assertEqual(result["tokens"], [outside])

    def test_excluded_confidence_cannot_overwrite_good_detection(self):
        image = Image.new("L", (40, 20), 255)
        image.paste(0, (9, 7, 26, 14))
        raw = sample(token("22"))
        raw["low"].append({"token": token("3")})
        result = enhance(image, [cell(0)], raw, unexpected)
        self.assertEqual(result["tokens"], raw["tokens"])
        self.assertEqual(result["local_probes"], 0)

    def test_disjoint_missing_ink_reread_in_occupied_cell(self):
        pic = Image.new("L", (40, 20), 255)
        pic.paste(0, (8, 2, 23, 8))
        pic.paste(0, (7, 12, 25, 18))
        raw = sample(token("Top", [6, 1, 24, 9]))
        result = enhance(pic, [cell(0)], raw, lambda imgs: [("ABC", .992)])
        self.assertEqual([t["text"] for t in result["tokens"]], ["Top", "ABC"])
        self.assertEqual(result["tokens"][1]["bbox"], [7, 12, 25, 18])
        self.assertEqual(result["local_probes"], 1)

    def test_weak_and_competing_local_results(self):
        image = Image.new("L", (40, 20), 255)
        image.paste(0, (10, 5, 30, 15))
        out = enhance(image, [cell(0)], sample(), lambda chips: [("O", .4)])
        self.assertFalse(out["tokens"])
        self.assertEqual(out["review"][0]["reason"], "unresolved_ink")
        for invalid in ([], [("x", 1.1)], [("a", .99), ("b", .99)]):
            with self.assertRaises(ValueError):
                enhance(image, [cell(0)], sample(), lambda chips: invalid)

    def test_border_rule_does_not_become_a_dash(self):
        image = Image.new("L", (40, 20), 255)
        image.paste(0, (0, 0, 40, 1))
        self.assertEqual(enhance(image, [cell(0)], sample(), unexpected)["local_probes"], 0)

    def test_physical_gutter_keeps_digits_and_original_data(self):
        pic = Image.new("L", (80, 20), 255)
        for x in (7, 50):
            pic.paste(0, (x, 5, x+21, 15))
        cells = [cell(0), cell(0, col=1)]
        raw = sample(token("12 34", [4, 3, 76, 17]))
        old = deepcopy(raw)
        res = enhance(pic, cells, raw, unexpected)
        self.assertEqual([t["text"] for t in res["tokens"]], ["12", "34"])
        self.assertEqual([t["line_num"] for t in res["tokens"]], [0, 1])
        self.assertEqual(raw, old)
        pic.paste(0, (27, 5, 51, 15))
        self.assertEqual(enhance(pic, cells, raw, unexpected)["tokens"], raw["tokens"])

    def test_no_owner_or_mismatched_evidence(self):
        self.assertEqual(provisional([token("Z")], [])[1], [None])
        bad = sample(token("5"))
        bad["lines"][0] = observation("6")
        with self.assertRaises(ValueError):
            enhance(Image.new("L", (40, 20)), [cell(0)], bad, unexpected)

    def test_drift_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"final/a.json"
            write_json(path, dict(id="a"))
            digest = sha(path)
            self.assertEqual(checked(Path(tmp), "final", "a", digest)["id"], "a")
            write_json(path, dict(id="x"))
            with self.assertRaises(ValueError):
                checked(Path(tmp), "final", "a", digest)

    def test_reuse_checks_complete_batch_order_and_bounds(self):
        selected = [(5, 2, [([1, 1, 5, 5], None)]), (6, 1, [([5, 1, 9, 5], None)])]
        saved = [dict(index=i, priority=1, lines=[dict(bbox=crops[0][0])]) for i, _, crops in selected]
        self.assertEqual(identical_views(selected, saved)[0]["priority"], 2)
        self.assertEqual(identical_views(selected*2, saved[1:], exclude=[5]), saved[1:])
        self.assertIsNone(identical_views(selected[::-1], saved))
        self.assertIsNone(identical_views(selected[:1], saved))
        saved[0]["lines"][0]["bbox"] = [0, 1, 5, 5]
        self.assertIsNone(identical_views(selected, saved))
