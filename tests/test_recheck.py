"""Isolated checks for the seven-arm recheck study, without corpus or weights."""
from copy import deepcopy
from importlib.util import find_spec
import unittest

import numpy as np
from PIL import Image

from recheck_ocr import fallback, remaining_views, replace_local, rescue_lines
from recheck_plan import choose, fold
from recheck_report import NUMBERS, error_count, summary
from tatr_ocr.context_consistency import TableContext
from tatr_ocr.recheck_rules import apply_rules, dot_ink, math_edit, ranked_edit, tiny_edit


def cell(text, row=0):
    return dict(text=text, bbox=[0, 0, 18, 10], row_nums=[row], column_nums=[0],
                ocr_confidence=.82, token_indices=[])


def obs(text):
    return text, .96, ({text: .94}, {text: .96})


class ExtraViews(unittest.TestCase):
    def test_faint_pixels_are_kept_without_importing_adjacent_cells(self):
        a = np.full((12, 18), 255, dtype='uint8')
        a[:, 14:] = 0
        self.assertEqual(rescue_lines(a, [0, 0, 12, 12]), [])
        a[9:11, 5:7] = 188
        rows = rescue_lines(a, [0, 0, 12, 12])
        self.assertEqual(rows[0][0], [5, 9, 7, 11])
        self.assertGreater(rows[0][1].shape[1], 6)

    def test_fallback_preserves_an_existing_good_read(self):
        image = Image.new("L", (18, 10), 255)
        image.paste(0, (5, 1, 8, 8))
        table = {"cells": [cell(""), cell("")]}
        current = [{"index": 0, "lines": [{"text": "x", "confidence": .95}]}]
        reads, count = fallback(image, table, current, lambda xs: [("3", .99)] * len(xs))
        self.assertEqual(count, 1)
        self.assertEqual(reads[0]["index"], 1)
        self.assertEqual(replace_local(current, reads)[0], current[0])

    def test_cutoff_only_adds_new_indices_and_both_views(self):
        patch = Image.new("L", (22, 9), 255)
        selected = [(i, 7, [([1, 1, 5, 5], patch)]) for i in range(18)]
        result = remaining_views(selected + selected, range(16), lambda xs: list(range(len(xs))))
        self.assertEqual([r["index"] for r in result], [16, 17])
        self.assertEqual(result[-1]["lines"][0]["contrast"], 3)


class Policies(unittest.TestCase):
    def test_dash_rewrite_has_limited_scope(self):
        cells = [cell("3-10"), cell("-0.1", 1), cell("24-hr", 2), cell("A-1", 3)]
        original = deepcopy(cells)
        result, counts = apply_rules(cells, {}, None, "D")
        self.assertEqual([r["text"] for r in result], ["3–10", "-0.1", "24-hr", "A-1"])
        self.assertEqual(cells, original)
        self.assertEqual(counts, {"range": 1})

    def test_leading_minus_needs_support_and_peers(self):
        ctx = TableContext([cell("-1"), cell("−2", 1), cell("−4", 2)])
        self.assertIsNone(math_edit(0, "-1", ctx, obs("-1")))
        self.assertEqual(math_edit(0, "-1", ctx, obs("−1"))[0], "−1")
        self.assertIsNone(math_edit(0, "-1", TableContext([cell("-1")]), obs("−1")))

    def test_dot_pixels_need_both_bodies_and_baseline(self):
        a = np.full((10, 18), 255, dtype="uint8")
        a[:, 0:6] = a[:, 12:18] = 0
        self.assertFalse(dot_ink(a, 2, 1))
        a[8:, 8:10] = 0
        self.assertTrue(dot_ink(a, 2, 1))
        self.assertFalse(dot_ink(a, 2, 0))
        a[:, 12:18] = 255
        self.assertFalse(dot_ink(a, 2, 1))

    def test_number_must_match_peer_precision_and_pixels(self):
        a = np.full((10, 18), 255, dtype="uint8")
        a[:, 0:6] = a[:, 12:18] = 0
        ctx = TableContext([cell("11"), cell("1.5", 1), cell("1.8", 2)])
        self.assertIsNone(tiny_edit(0, "11", ctx, obs("1.1"), a))
        a[8:, 8:10] = 0
        self.assertEqual(tiny_edit(0, "11", ctx, obs("1.1"), a), ("1.1", "separator_ink"))
        self.assertIsNone(tiny_edit(0, "11", ctx, obs("1.2"), a))

    def test_rank_does_not_create_digits_or_remove_signs(self):
        for old, new in [("123", "128"), ("-1.2", "1.2"), ("12.3", "123"), ("abc", "xyz")]:
            self.assertIsNone(ranked_edit(0, old, TableContext([cell(old)]), obs(new)))

    def test_rank_needs_evidence_and_respects_token_splits(self):
        c = cell("Interventlon")
        self.assertEqual(ranked_edit(0, c["text"], TableContext([c]), obs("Intervention"))[0], "Intervention")
        self.assertIsNone(ranked_edit(0, c["text"], TableContext([c]), ("Intervention", .99, ())))
        c["token_fragments"] = [1]
        result, counts = apply_rules([c], {0: obs("Intervention")}, None, "F")
        self.assertFalse(counts)
        self.assertEqual(result, [c])


class Reporting(unittest.TestCase):
    @unittest.skipUnless(find_spec("fitz"), "Run pipeline checks in the TATR environment")
    def test_local_paths_may_change_but_ocr_weights_cannot(self):
        from run_recheck import check_baseline_settings
        existing = {"raw": {"ocr": {"manifest_sha256": "local", "models": {"rec": "abc"}}}}
        saved = deepcopy(existing)
        saved["raw"]["ocr"]["manifest_sha256"] = "archived"
        check_baseline_settings(existing, saved)
        existing["raw"]["ocr"]["models"]["rec"] = "other"
        with self.assertRaises(ValueError):
            check_baseline_settings(existing, saved)

    def test_selection_holds_out_own_paper(self):
        scores = [dict.fromkeys("ABCDEF", (0, 1)) for _ in range(5)]
        scores[0]["B"] = (1, 2)
        scores[1]["C"] = (0, 2)
        scores[2]["D"] = (1, 0)
        plan = choose(scores)
        self.assertEqual(plan["full"], "BCD")
        self.assertEqual(plan["folds"][fold(1)], "CD")
        self.assertEqual(plan["folds"][fold(2)], "BD")
        scores[0]["B"] = (0, 0)
        self.assertEqual(choose(scores)["folds"][0], "CD")

    def test_count_merged_cell_once_and_distinguish_layout(self):
        expected = [{"column_nums": [0, 1], "row_nums": [0], "cell_text": "1"}]
        self.assertEqual(error_count(expected, [dict(cell(""), column_nums=[1, 0])]), 1)
        self.assertEqual(error_count(expected, [cell("1")]), -1)

    def sample(self):
        rows = []
        for i in range(5):
            for arm in [*"ABCDEFG", "held"]:
                row = dict.fromkeys(NUMBERS, 0)
                hit = int(arm in ("D", "G", "held"))
                recipe = "D" if hit else "" if arm == "A" else arm
                row.update(index=i+1, id=f"PMC{i}_table_0", category="simple", arm=arm,
                           recipe=recipe, result_kind="exact" if hit else "symbols", actions="{}",
                           same_layout=1, reference_cells=1, matched_cells=hit, changed=hit, fixed=hit,
                           one_cell_off=1-hit, wrong_cells=1-hit, strict_table=hit, acc_con=hit, trimmed_grid=hit)
                rows.append(row)
        return rows

    def test_summary_accounts_for_every_change(self):
        result = summary(self.sample(), 100)
        self.assertEqual(result["arms"]["G"]["net"], 5)
        self.assertEqual(result["arms"]["D"]["gains_from_one"], 5)
        self.assertEqual(sum("p_holm" in t for t in result["comparisons"]), 10)

    def test_bad_pairing_or_changed_initial_ocr_fails(self):
        for key, value in (("ocr_exact", 1), ("id", "abc"), ("fixed", 9), ("recipe", "F")):
            rows = self.sample()
            rows[1][key] = value
            with self.assertRaises(ValueError):
                summary(rows, 100)
        with self.assertRaises(ValueError):
            summary(self.sample()[:-1], 100)
