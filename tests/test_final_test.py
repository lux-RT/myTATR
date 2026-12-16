from contextlib import redirect_stderr
import csv
import io
from statistics import mean, median
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import run_benchmark as runner
from tatr_ocr.final_examples import differences, select_examples
from tatr_ocr.final_results import intervals, MODES, STAGES, GROUPS
from tatr_ocr.benchmark import METRICS
from tatr_ocr.cell_metrics import rates
from tatr_ocr.fusion import FEATURES
from tatr_ocr.validation import article, final_test_sample


class HeldOutTest(TestCase):
    def test_final_options_and_legacy_defaults(self):
        with patch("sys.argv", ["run_benchmark.py", "final-test"]), \
                patch("tatr_ocr.final_benchmark.run_final") as run:
            runner.main()
        args = run.call_args.args[0]
        self.assertEqual((args.count, args.seed, args.threads, args.workers), (5000, 20261216, 2, 3))
        self.assertEqual((args.split, args.postprocess), ("test", list(FEATURES)))
        self.assertTrue(args.cell_ocr and args.character_ocr and args.layout_refine and args.current_only)
        with patch("sys.argv", ["run_benchmark.py", "all"]), patch.object(runner, "run_all") as run:
            runner.main()
        args = run.call_args.args[0]
        self.assertEqual((args.count, args.seed, args.threads, args.workers), (1000, 42, 3, 2))
        for invalid in (["--split", "val"], ["--reuse-cache", "raw"], ["--cell-ocr"]):
            with patch("sys.argv", ["run_benchmark.py", "final-test", *invalid]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main()

    def test_all_frozen_sources_excluded_at_article_level(self):
        path = runner.ROOT / "docs/final-test/manifest.json"
        m = runner.read_json(path)
        ids = [s["id"] for s in m["samples"]]
        self.assertEqual((m["count"], m["split"], m["seed"], m["population"]), (5000, "test", 20261216, 93834))
        self.assertEqual(len(ids), 5000)
        self.assertEqual(len(set(map(article, ids))), 5000)
        self.assertEqual(m["overlap_articles"], 0)
        self.assertEqual([s["index"] for s in m["samples"]], list(range(1, 5001)))
        prior = set()
        for rel in ("docs/benchmark-1000/manifest.json", "docs/postprocessing/validation/manifest.json",
                    "docs/cell-ablation/validation-manifest.json", "docs/final-test/early-samples.json"):
            prior.update(article(s["id"]) for s in runner.read_json(runner.ROOT / rel)["samples"])
        with (runner.ROOT / "docs/layout-refinement/holdout/metrics.csv").open(encoding="utf-8-sig") as f:
            prior.update(article(s["id"]) for s in csv.DictReader(f))
        prior.update(article(Path(s["source_file"]).stem) for s in
                     runner.read_json(runner.ROOT / "sample_images/manifest.json")["samples"])
        self.assertEqual(m["excluded_articles"], len(prior))
        self.assertFalse(prior.intersection(map(article, ids)))
        population = [p + "_table_999" for p in prior] + ids
        selected, details = final_test_sample(population, 5000, m["seed"])
        self.assertEqual(set(selected), set(ids))
        self.assertEqual(selected, final_test_sample(reversed(population), 5000, m["seed"])[0])
        self.assertEqual(details["excluded_articles"], len(prior))

    def test_paired_intervals_do_not_treat_large_tables_as_independent_cells(self):
        def record(gold, old, new):
            return {mode: {"cell_scores": {"reference_cells": gold, "matched_cells": matches}}
                    for mode, matches in (("original", old), ("latest", new))}
        result = intervals([record(10, 1, 3), record(100, 60, 80)], replicates=500)
        for bound in result["delta_pp"]:
            self.assertAlmostEqual(bound, 20.)
        self.assertEqual(result["original"], [.1, .6])
        self.assertEqual(result["latest"], [.3, .8])

    def test_example_preserves_counts_and_special_characters(self):
        def cell(text, col):
            return dict(text=text, row_nums=[0, 1], column_nums=[col], bbox=[1, 1, 2, 2])
        truth = [cell("X\n", 0), cell("34", 1)]
        old = [cell("X", 0), cell("34", 1)]
        new = [cell("X\n", 0), cell("43", 1), cell("extra", 3)]
        results = list(differences(truth, old, new))
        self.assertEqual([r[0] for r in results], ["修对", "误改", "额外预测"])
        self.assertEqual(results[0][1:3], ["1、2", "1"])
        self.assertIn("\\n", results[0][3])
        self.assertEqual([r[6:8] for r in results], [[1, 0], [0, 1], [0, 0]])

    def test_example_selection_uses_manifest_order_within_each_stratum(self):
        def record(name, fixed):
            return {"id": name, "category": "simple", "fixed": fixed, "broken": 0,
                    "original": {"metrics": {"acc_con": 0}, "error": None},
                    "latest": {"metrics": {"grits_top": 1., "acc_con": 1.}, "error": None,
                               "cell_scores": {"reference_cells": 20, "cell_match": 1.}}}
        first, second = record("one", 1), record("two", 10)
        self.assertEqual(select_examples([first, second]), [("简单表整表修对", first)])


class PublishedFinalTest(TestCase):
    def test_per_table_results_reproduce_count_metrics_and_times(self):
        folder = runner.ROOT / "docs/final-test"
        summary = runner.read_json(folder / "summary.json")
        for filename, digest in summary["sha256"].items():
            self.assertEqual(runner.sha(folder / filename), digest)
        manifest = runner.read_json(folder / "manifest.json")
        with (folder / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual([(int(r["index"]), r["id"]) for r in records],
                         [(s["index"], s["id"]) for s in manifest["samples"]])
        for r in records:
            self.assertEqual(r["original_reference_cells"], r["latest_reference_cells"])
            self.assertEqual(int(r["latest_matched_cells"]) - int(r["original_matched_cells"]),
                             int(r["fixed"]) - int(r["broken"]))
            shared = float(r["structure_seconds"]) + float(r["ocr_seconds"])
            self.assertAlmostEqual(float(r["original_seconds"]), shared + float(r["original_fusion_seconds"]))
            self.assertAlmostEqual(float(r["latest_seconds"]), sum(
                float(r[k + "_seconds"]) for k in STAGES if k != "original_fusion"))
        for group in GROUPS:
            rows = [r for r in records if group == "all" or r["category"] == group]
            delta = summary["paired"][group]
            gold = sum(int(r["original_reference_cells"]) for r in rows)
            for key in ("fixed", "broken"):
                self.assertEqual(sum(int(r[key]) for r in rows), delta[key])
            self.assertAlmostEqual(100*(delta["fixed"]-delta["broken"])/gold, delta["delta_pp"]["cell_match"])
            for mode in MODES:
                result = summary[mode][group]
                self.assertEqual(len(rows), result["num_tables"])
                self.assertEqual(sum(bool(r[mode + "_error"]) for r in rows), result["failures"])
                matched = sum(int(r[mode + "_matched_cells"]) for r in rows)
                predicted = sum(int(r[mode + "_predicted_cells"]) for r in rows)
                for k, value in rates(matched, gold, predicted).items():
                    self.assertEqual(result[k], value)
                for metric in METRICS:
                    self.assertAlmostEqual(mean(float(r[mode+"_"+metric]) for r in rows), result[metric], places=11)
                times = [float(r[mode + "_seconds"]) for r in rows]
                self.assertAlmostEqual(mean(times), result["seconds"]["mean"])
                self.assertAlmostEqual(median(times), result["seconds"]["median"])
        cases = runner.read_json(folder / "examples.json")
        self.assertEqual(len({s["id"] for s in cases}), len(cases))
        self.assertTrue(all(records[s["index"]-1]["id"] == s["id"] for s in cases))
