"""Checks for stage separation and strict score definitions."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from enhancement_report import compare, render, uncertainty


def truth(text, col=0):
    return dict(column_nums=[col], row_nums=[0], cell_text=text, bbox=[col*20, 0, col*20+20, 10])


def result(s, col=0):
    return dict(column_nums=[col], row_nums=[0], text=s, bbox=[col*20, 0, col*20+20, 10])


class Report(unittest.TestCase):
    def test_bootstrap_preserves_pairs_and_nonempty_denominators(self):
        rows = [dict(raw_exact=0, ocr_exact=1, acc_con=1, previous_exact=1,
                     matched_cells=n, previous_matched=n//2, reference_cells=n) for n in (2, 20, 100)]
        scores = uncertainty(rows, iterations=100)
        self.assertEqual(scores["cells"], {"lo_pp": 50., "hi_pp": 50.})
        self.assertEqual(scores["table"]["paired_exact_p"], 1.)
        self.assertEqual(scores["ocr"]["paired_exact_p"], .25)

    def test_paired_movements(self):
        rows = [{"a": a, "b": b} for a, b in [(0, 1), (0, 1), (1, 0), (1, 1)]]
        self.assertEqual(compare(rows, "a", "b"), dict(before=2, after=3, gained=2, lost=1))

    def test_do_not_inject_reference_text_into_public_output(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"doc.html"
            render([], {}, path, {"row": "</script><b>unsafe</b>"})
            self.assertNotIn("<b>unsafe", path.read_text(encoding="utf-8"))
            render([], {}, path)
            self.assertNotIn("unsafe", path.read_text(encoding="utf-8"))


@unittest.skipUnless(find_spec("fitz"), "Needs TATR environment")
class Scores(unittest.TestCase):
    def test_exactly_one_edit_on_entire_table(self):
        from score_enhanced_table import single_character
        for a, b in (("1.2", "12"), ("A", "A†"), ("–", "-"), ("", "*")):
            self.assertEqual(single_character([[1, 1, a, "raw", b]]), 1)
        for a, b in (("12", "12"), ("A", "A††"), ("−3", "-2")):
            self.assertEqual(single_character([[1, 1, a, b]]), 0)
        self.assertEqual(single_character([[1, 1, "x", "y"], [1, 2, "x", "y"]]), 0)

    def test_refuse_unfinished_run(self):
        from score_enhanced_table import freeze
        with TemporaryDirectory() as folder, self.assertRaises((FileNotFoundError, ValueError)):
            freeze(Path(folder), Path(folder))

    def test_delimiters_count_as_errors_space_handling_is_stage_specific(self):
        from score_enhanced_table import differences
        cells = [truth("3 – 4")]
        detail, cases = differences(cells, [result("3-4")], [result("3–4")], [result("3–4")])
        self.assertEqual(detail["ocr_kind"], "exact")
        self.assertEqual(detail["ocr_fixed"], 1)
        self.assertEqual(cases["table"], [[1, 1, "3 – 4", "3–4"]])
        detail, _ = differences(cells, [result("3–4")], [result("3-4")], [result("3-4")])
        self.assertEqual(detail["ocr_kind"], "symbols")
        self.assertEqual(detail["ocr_broken"], 1)

    def test_crossing_does_not_pass_even_if_stream_agrees(self):
        from score_enhanced_table import differences
        cells = [truth("A"), truth("B", 1)]
        detail, cases = differences(cells, [], [result("AB")], [result("AB")])
        self.assertEqual(detail["ocr_kind"], "boundary")
        self.assertEqual(detail["ocr_wrong"], 2)
        self.assertEqual(detail["wrong_cells"], -1)
        self.assertIn("layout", cases)

    def test_blank_cell_with_spurious_ink_fails_full_read(self):
        from score_enhanced_table import differences
        cells = [truth("A"), truth("", 1)]
        detail, _ = differences(cells, [result("A")], [result("A"), result("-", 1)],
                                [result("A"), result("-", 1)])
        self.assertEqual(detail["ocr_kind"], "symbols")
        self.assertEqual(detail["ocr_broken"], 0)
        self.assertEqual(detail["wrong_cells"], 1)
