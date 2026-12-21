"""Fast diagram experiment tests without model weights or PubTables downloads."""
from contextlib import ExitStack
from copy import deepcopy
import unittest
from unittest.mock import patch

from PIL import Image

import diagram_ablation as exp
import run_diagram_ablation as report
import table_enhance_worker as production


def cell(text="7"):
    return dict(text=text, row_nums=[0], column_nums=[0], bbox=[0, 0, 20, 20], token_indices=[],
                ocr_confidence=.98, **{"column header": False, "projected row header": False})


class DiagramTests(unittest.TestCase):
    def test_full_review_matches_inference_on_blank_crop(self):
        image = Image.new("RGB", (20, 20), "white")
        table = {"cells": [cell()]}
        with patch.multiple(production, CELL=None, CHAR=None, CACHE=None, create=True):
            expected = production.finish(image, {"table": table}, {"tokens": []})
        actual = exp.review(image, table, [], "full", None, None)
        self.assertEqual(actual, expected["table"])

    def test_review_disables_only_selected_stage(self):
        image = Image.new("RGB", (20, 20), "white")
        table = {"cells": [cell()]}
        for arm in ("full", "local", "context", "character", "layout"):
            with self.subTest(arm=arm), ExitStack() as stack:
                spies = {k: stack.enter_context(patch.object(exp, k, wraps=getattr(exp, k)))
                         for k in ("recognize_cells", "fallback", "combine", "refine",
                                   "read_views", "refine_layout", "apply_rules")}
                exp.review(image, table, [], arm, None, None)
                for k in ("recognize_cells", "fallback"):
                    self.assertEqual(spies[k].called, arm != "local")
                for k in ("refine", "read_views"):
                    self.assertEqual(spies[k].called, arm != "character")
                self.assertEqual(spies["refine_layout"].called, arm != "layout")
                policy = "confidence" if arm == "context" else "context"
                self.assertEqual(spies["combine"].call_args.kwargs["policy"], policy)
                spies["apply_rules"].assert_called_once()

    def test_both_assignments_and_provisional_geometry(self):
        reads, calls = [], []

        def read(image, geometry, raw, medium, model):
            reads.append(geometry)
            return ["small"], ["both"]

        def assign(objects, tokens, *args, features=(), **kwargs):
            if tokens:
                calls.append((tokens[0], frozenset(features)))
            return {"cells": [cell(tokens[0] if tokens else "")]}

        with patch.multiple(exp, CELL=None, CHAR=None, create=True), \
                patch.object(exp, "readings", read), patch.object(exp, "fuse", assign), \
                patch.object(exp, "review", side_effect=lambda im, first, *args: first):
            arms = exp.variants(None, {"geometry": [], "objects": []}, None, None)
        self.assertEqual(tuple(arms), exp.ARMS)
        self.assertEqual(len(reads), 2)
        self.assertEqual(reads[1][0]["bbox"], [0, 0, 20, 20])
        for arm in exp.FEATURES:
            for kind in ("small", "both"):
                self.assertEqual(calls.count((kind, frozenset(exp.FEATURES)-{arm})), 1)
        self.assertEqual(arms["dual"][0][2], "small")
        self.assertTrue(all(cells[0][2] == "both" for arm, cells in arms.items() if arm != "dual"))

    def test_character_batch_order_and_changed_padding(self):
        calls = []

        def read(patches):
            calls.append([p.width for p in patches])
            return [(p.width, patches[-1].width) for p in patches]

        fn = exp.character_batches(read)
        crops = [Image.new("L", (w, 48)) for w in [42, 25, 18, 14, 15, 16, 11]]
        expected = [(p.width, 42 if p.width == 42 else 25) for p in crops]
        self.assertEqual(fn(crops), expected)
        self.assertEqual(fn(list(reversed(crops))), expected[::-1])
        self.assertEqual(len(calls), 2)
        crops[1] = Image.new("L", (31, 48))
        self.assertEqual(fn(crops)[-1], (11, 31))
        self.assertEqual(len(calls), 3)

    def test_merged_cells_whitespace_and_paired_signs(self):
        gold = [{"row_nums": [0], "column_nums": [0, 1], "cell_text": "A B"}]
        arms = {arm: [[[0], [0, 1], "A B"]] for arm in exp.ARMS}
        arms["text"][0][2] = "A\nB"
        arms["conflict"] = [[[0], [0], "A B"], [[0], [1], "A B"]]
        rows = report.measures(gold, arms)
        by_arm = {r["arm"]: r for r in rows}
        self.assertEqual(by_arm["full"]["matched"], 1)
        self.assertEqual(by_arm["text"]["exact"], 0)
        self.assertEqual(by_arm["text"]["full_only"], 1)
        self.assertEqual(by_arm["conflict"]["matched"], 0)
        self.assertEqual(by_arm["conflict"]["exact"], 1)
        arms["full"], arms["text"] = arms["text"], arms["full"]
        reverse = report.measures(gold, arms)
        self.assertEqual(reverse[exp.ARMS.index("text")]["arm_only"], 1)

    def test_summary_rejects_incomplete_pairs_and_counts_cells_not_per_table_rates(self):
        samples = [dict(index=1, id="a_table_1"), dict(index=2, id="b_table_1")]
        rows = [dict(**sample, arm=arm, reference=n, matched=n-int(arm == "text" and n == 1),
                     full_only=int(arm == "text" and n == 1), arm_only=0, invalid_grid=0,
                     exact=int(arm != "text" or n != 1))
                for sample, n in zip(samples, [1, 9]) for arm in exp.ARMS]
        self.assertEqual(report.summarize(rows, samples)["results"]["text"]["gain_cell_pp"], 10)
        for bad in (rows[:-1], rows[::-1]):
            with self.assertRaises(ValueError):
                report.summarize(bad, samples)
        bad = deepcopy(rows)
        bad[1]["arm_only"] = 1
        with self.assertRaises(ValueError):
            report.summarize(bad, samples)
