from collections import Counter
from copy import deepcopy
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

import run_benchmark
from ablation_ocr import BatchCache, build
from cell_ocr import table_digest
from tatr_ocr.ablation_inputs import check_local
from tatr_ocr.benchmark import summarize as benchmark_summary
from tatr_ocr.candidate_fusion import combine
from tatr_ocr.cell_ablation import evaluate_arms, predict_arms
from tatr_ocr.cell_crop import recognize_cells
from tatr_ocr.cell_metrics import cell_scores, rates
from tatr_ocr.character_fusion import refine
from tatr_ocr.fusion import FEATURES, fuse
from tatr_ocr.multiscale import read_views
from tatr_ocr.paired_cells import INTERVENTIONS, PAIRS, paired_intervals, report, summarize
from tatr_ocr.validation import article, choose_unseen


def cell(row=0, columns=(0,), text="alpha"):
    return {"row_nums": [row], "column_nums": list(columns), "cell_text": text}


class CellMetricTests(unittest.TestCase):
    def test_spans_and_text_are_exact_empty_reference_cells_are_excluded(self):
        truth = [cell(columns=(0, 1)), cell(1), cell(2, text=""), cell(3, text="a\nb")]
        predicted = [cell(columns=(1, 0)), cell(columns=(1, 0)), cell(1, text="Alpha"),
                     cell(2, text="added"), cell(3, text="a b")]
        self.assertEqual(cell_scores(truth, predicted), rates(1, 3, 5))
        self.assertEqual(cell_scores([cell(columns=(0, 1))], [cell(), cell(columns=(1,))]),
                         rates(0, 1, 2))
        self.assertEqual(cell_scores([cell(0)], [cell(1)]), rates(0, 1, 1))
        self.assertEqual(cell_scores([cell(0)], [cell(text="alpha ")]), rates(0, 1, 1))

    def test_zero_denominators_and_failures(self):
        self.assertIsNone(cell_scores([cell(text="")], [])["cell_match"])
        score = cell_scores([cell()], [])
        self.assertEqual((score["cell_match"], score["cell_f1"]), (0, 0))
        self.assertIsNone(score["cell_precision"])
        with self.assertRaises(ValueError):
            rates(2, 1, 2)

    def test_summary_pools_counts_instead_of_averaging_table_rates(self):
        rows = [{"id": str(i), "category": "simple", "cell_scores": s,
                 "metrics": dict.fromkeys(("acc_con", "grits_top", "grits_con", "grits_loc"), 0.)}
                for i, s in enumerate([rates(1, 1, 1), rates(0, 9, 0)])]
        self.assertEqual(benchmark_summary(rows, 2)["all"]["cell_match"], .1)

    def test_bootstrap_clusters_by_article_and_keeps_denominator(self):
        rows = [{"id": "PMC1_table_" + str(i),
                 "scores": {"a": rates(0, n, n), "b": rates(1, n, n)}}
                for i, n in enumerate([1, 9])]
        pair = [("text", "a", "b")]
        result = paired_intervals(rows, pair, 50)["text"]
        self.assertEqual(result["ci95_pp"], [20., 20.])
        self.assertEqual(result["bonferroni_pp"], [20., 20.])
        rows[1]["scores"]["a"] = rates(0, 10, 9)
        with self.assertRaises(ValueError):
            paired_intervals(rows, pair, 50)


class AblationTests(unittest.TestCase):
    def test_identical_batches_reuse_predictions_and_changed_padding_forces_refresh(self):
        calls = []

        def reader(images):
            calls.append(len(images))
            return [p.width for p in images]

        counts = Counter()
        cache = BatchCache(reader, "character", counts)
        patches = [Image.new("L", (x, 8), "white") for x in range(1, 8)]
        values = list(range(1, 8))
        self.assertEqual(cache(patches, values), values)
        self.assertEqual(cache(patches[::-1]), values[::-1])
        self.assertFalse(calls)
        patches[3].putpixel((1, 1), 0)
        self.assertEqual(cache(patches), values)
        self.assertEqual(calls, [6])
        self.assertEqual(counts["character_reused"], 8)
        patches[5] = Image.new("L", (26, 8))
        self.assertEqual(cache(patches)[5], 26)
        self.assertEqual(calls, [6, 6, 1])

    def test_guard_and_plain_switches_are_independent(self):
        row = {"row_nums": [0], "column_nums": [0], "text": "60", "ocr_confidence": .99,
               "second_pass": {"accepted": True, "original": "600", "original_confidence": .7}}
        table = {"cells": [row]}
        self.assertEqual(refine(table, [], {})["cells"][0]["text"], "600")
        self.assertEqual(refine(table, [], {}, protect=False)["cells"][0]["text"], "60")
        plain = [{"index": 0, "lines": [{"plain": {"confidence": .97, "greedy": "60",
                                                    "paths": [["60", 1.]]}}]}]
        self.assertEqual(refine(table, plain, {}, enhanced=False, protect=False)["cells"], [row])
        self.assertEqual(table["cells"][0]["text"], "60")

    def test_stale_candidate_detection(self):
        sample = {"id": "x", "image_sha256": "1"}
        table = {"cells": [cell()]}
        record = dict(sample, table_sha256=table_digest(table))
        check_local(record, sample, table)
        with self.assertRaises(ValueError):
            check_local(record, sample, {"cells": [cell(2)]})

    def test_complete_experiment_with_synthetic_readers(self):
        image = Image.new("RGB", (80, 40), "white")
        ImageDraw.Draw(image).rectangle((5, 6, 16, 12), fill="black")
        objects = [{"label": k, "score": .99, "bbox": [0, top, 80, bottom]}
                   for k, top, bottom in [("table", 0, 40), ("table row", 0, 20),
                                          ("table row", 20, 40), ("table column", 0, 40)]]
        tokens = [{"text": "a", "bbox": [5, 6, 16, 12], "confidence": .88,
                   "block_num": 0, "span_num": 0, "line_num": 0}]
        full = fuse(objects, tokens, features=FEATURES, image=image)
        variant = fuse(objects, tokens, features=FEATURES[1:], image=image)
        first = {"full": full, "variants": {"boundary": variant}}

        def cell_reader(images):
            return [("a", .98) for _ in images]

        def char_reader(images):
            return [{"confidence": .98, "greedy": "a", "paths": [["a", 1.]]} for _ in images]

        local = {"candidates": recognize_cells(image, full, cell_reader)}
        base = combine(full, local["candidates"])
        chars = {"rows": read_views(image, base, char_reader)}
        extra = build(image, first, local, chars, cell_reader, char_reader, 16)
        self.assertEqual(extra["variants"]["local"]["candidates"], [])
        tables = predict_arms(image, objects, tokens, first, local, chars, extra)
        self.assertEqual(len(INTERVENTIONS), 9)
        self.assertEqual(len(tables), 21)
        self.assertEqual(tables["nine"], refine(base, chars["rows"], {}))
        self.assertNotIn("layout_refinement", tables["nine"])
        truth = [dict(cell(i, text=text), bbox=[0, i*20, 80, i*20+20], header=False,
                      subheader=False) for i, text in enumerate(("a", ""))]
        scores, changes, official = evaluate_arms(tables, truth)
        self.assertEqual(set(changes), {k for k, _, _ in PAIRS})
        sample = {"index": 1, "id": "PMC99_table_1"}
        records = [dict(sample, scores=scores, changes=changes, official=official,
                        category="simple", ocr_counts=extra["counts"])]
        manifest = {"samples": [sample], "count": 1, "seed": 42, "split": "test"}
        with TemporaryDirectory() as tmp:
            for name in ("scoring-config.json", "inputs-config.json"):
                run_benchmark.write_json(Path(tmp) / name, {"fixture": True})
            report(Path(tmp), records, manifest)
            saved = run_benchmark.read_json(Path(tmp) / "summary.json")
            self.assertEqual(saved["arms"]["nine"]["cell_match"], 1.)
            self.assertEqual(len(saved["comparisons"]), len(PAIRS))
        with self.assertRaises(ValueError):
            summarize([], manifest)
        stale = deepcopy(extra)
        stale["plain"] = []
        with self.assertRaises(ValueError):
            predict_arms(image, objects, tokens, first, local, chars, stale)


class ExperimentCliTests(unittest.TestCase):
    def test_validation_excludes_prior_articles_before_sampling(self):
        ids = ["PMC1_table_0", "PMC1_table_1", "PMC2_table_1", "PMC3_table_4", "PMC4_table_1"]
        sample = choose_unseen(ids, {"PMC2"}, 3, 42)
        self.assertEqual(sample, choose_unseen(reversed(ids), {"PMC2"}, 3, 42))
        self.assertEqual(set(map(article, sample)), {"PMC1", "PMC3", "PMC4"})
        with self.assertRaises(ValueError):
            choose_unseen(ids, {"PMC2"}, 4, 42)

    def test_frozen_experiment_defaults_and_unsupported_options(self):
        with patch("sys.argv", ["run_benchmark.py", "cell-ablate"]), \
                patch("tatr_ocr.cell_ablation.run_ablation") as run:
            run_benchmark.main()
            args = run.call_args.args[0]
            self.assertEqual((args.count, args.seed), (1000, 42))
        with patch("sys.argv", ["run_benchmark.py", "validation"]), \
                patch("tatr_ocr.enhanced_benchmark.run_enhanced") as run:
            run_benchmark.main()
            args = run.call_args.args[0]
            self.assertTrue(args.layout_refine and args.character_ocr and args.cell_ocr)
            self.assertEqual((args.count, args.seed, args.split), (1000, 20261215, "val"))
        with patch("sys.argv", ["run_benchmark.py", "cell-ablate", "--cell-ocr"]), \
                redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            run_benchmark.main()
