"""The public report must be reproducible without the local corpus or models."""
from itertools import product
import unittest

import numpy as np

from preprocess_ocr import ARMS
from preprocess_report import COUNTS, holm, signed_test, summarize
from tatr_ocr.table_diagnostics import diagnose


def sample_rows():
    rows = []
    for i, n in enumerate((1, 9)):
        for arm in ARMS:
            hit = int(arm == "native" and not i)
            row = dict.fromkeys(COUNTS, 0)
            row.update(id=f"PMC{i}_table_0", index=i+1, category="simple", width=800, height=410,
                       arm=arm, source="x2" if arm == "adaptive" else arm,
                       reference_cells=n, matched_cells=hit, fixed=hit, ocr_exact=hit, acc_con=hit,
                       result_kind="exact" if hit else "other", same_layout=1, strict_table=hit)
            rows.append(row)
    return rows


class WholeTables(unittest.TestCase):
    @staticmethod
    def check_cells(before, after):
        gold = [dict(row_nums=[0], column_nums=[i], cell_text=x) for i, x in enumerate(before)]
        guess = [dict(row_nums=[0], column_nums=[i], text=x) for i, x in enumerate(after)]
        return diagnose(gold, guess, int(before == after))

    def test_single_missing_sign_is_strict(self):
        for x, y in [("−1", "1"), ("0.20", "020"), ("12**", "12*"), ("±", "")]:
            d = self.check_cells(["", x], ["", y])
            self.assertEqual((d["result_kind"], d["one_cell_off"], d["one_symbol_short"]), ("symbols", 1, 1))
        for x, y in [("−2", "-2"), ("1 2*", "12"), ("3", ""), ("", "%"), ("1..", "1")]:
            self.assertEqual(self.check_cells([x], [y])["one_symbol_short"], 0)

    def test_distinguishes_blanks_spaces_and_layout_errors(self):
        self.assertEqual(self.check_cells(["A", ""], ["A", ""])["strict_table"], 1)
        self.assertEqual(self.check_cells(["A\nB"], ["AB"])["result_kind"], "whitespace")
        self.assertEqual(self.check_cells(["A", ""], ["B", "*"])["one_cell_off"], 0)
        self.assertEqual(self.check_cells(["A", ""], ["B"])["result_kind"], "shape")
        gold = [dict(row_nums=[0], column_nums=[0, 1], cell_text="")]
        guess = [dict(row_nums=[0], column_nums=[i], text="") for i in (1, 0)]
        full = diagnose(gold, guess, 1)
        self.assertEqual((full["result_kind"], full["strict_table"]), ("exact", 0))
        guess[0]["text"] = "1"
        partial = diagnose(gold, guess, 0)
        self.assertEqual((partial["result_kind"], partial["one_cell_off"]), ("spans", 0))

    def test_wrong_merged_cell_counts_once(self):
        spans = dict(row_nums=[1, 2], column_nums=[1, 2])
        result = diagnose([dict(spans, cell_text="2%")], [dict(spans, text="2")], 0)
        self.assertEqual(result["one_cell_off"], 1)
        self.assertEqual(result["one_symbol_short"], 1)


class Inference(unittest.TestCase):
    def test_exact_permutation_including_ties(self):
        for ds in ([], [0, 0], [1, 1, 1, 1], [-1, 4, -2, 3, 0, 1], [-2, 2, 0]):
            flips = [sum(x*y for x, y in zip(ds, signs)) for signs in product([-1, 1], repeat=len(ds))]
            expected = np.mean([abs(x) >= abs(sum(ds)) for x in flips])
            self.assertEqual(signed_test(ds), expected)

    def test_adjustment_is_monotone_in_sorted_order(self):
        tests = [{"p": p} for p in (.04, .5, .001, .03)]
        holm(tests)
        self.assertTrue(np.allclose([t["p_holm"] for t in tests], [.09, .5, .004, .09]))

    def test_weight_by_cells_and_resample_paired_articles(self):
        report = summarize(sample_rows(), draws=500)
        self.assertEqual(len(report["comparisons"]), 18)
        self.assertEqual(report["arms"]["native"]["cell_match"], .1)
        for t in report["comparisons"]:
            if t["arm"] == "native":
                self.assertEqual(t["delta_pp"], 10 if t["metric"] == "matched_cells" else 50)
                self.assertEqual(t["better_tables"], 1)
                self.assertEqual(t["ci95_pp"], [0., 100.])
            else:
                self.assertEqual(t["ci95_pp"], [0., 0.])
        self.assertEqual(summarize(sample_rows(), draws=500), report)

    def test_reject_incomplete_or_misaligned_pairs(self):
        with self.assertRaises(ValueError):
            summarize(sample_rows()[:-1])
        for key, value in (("id", "wrong"), ("fixed", 1), ("reference_cells", 10),
                           ("height", 0), ("source", "sharp")):
            rows = sample_rows()
            rows[-1][key] = value
            with self.assertRaises(ValueError):
                summarize(rows)

    def test_reject_repeated_articles(self):
        rows = sample_rows()
        for row in rows:
            if row["index"] == 2:
                row["id"] = "PMC0_table_1"
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_raw_and_final_can_disagree_in_both_directions(self):
        rows = sample_rows()
        for row in rows:
            if row["arm"] == "native":
                row["acc_con"] = 1 - row["ocr_exact"]
                row["strict_table"] = row["acc_con"]
                row["result_kind"] = "exact" if row["acc_con"] else "other"
        result = summarize(rows, draws=100)["arms"]
        self.assertEqual(result["native"]["raw_and_final"],
                         {"both": 0, "raw_only": 1, "final_only": 1, "neither": 0})
        self.assertEqual(result["x2"]["raw_and_final"]["neither"], 2)
        rows[0]["ocr_exact"] = 2
        with self.assertRaises(ValueError):
            summarize(rows, draws=100)
