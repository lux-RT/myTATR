from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from cell_ocr import table_digest
import run_benchmark as runner
from run_benchmark import read_json, sha, write_json
from run_table_ocr import build_parser, resolve_refinements
from tatr_ocr import enhanced_benchmark as enhanced
from tatr_ocr.fusion import FEATURES


class EnhancedArguments(unittest.TestCase):
    def test_image_and_benchmark_switches_enable_identical_stages(self):
        for options in (["--postprocess", "text"], ["--cell-ocr"], ["--character-ocr"],
                        ["--layout-refine"], ["--layout-refine", "--postprocess", "boundary"]):
            single = build_parser().parse_args(options)
            resolve_refinements(single)
            with self.subTest(options=options), patch.object(enhanced, "run_enhanced") as run, \
                    patch("sys.argv", ["run_benchmark.py", "all", *options, "--threads", "2"]):
                runner.main()
                args = run.call_args.args[0]
                for key in ("postprocess", "cell_ocr", "character_ocr", "layout_refine"):
                    self.assertEqual(getattr(args, key), getattr(single, key))
                self.assertEqual((args.count, args.seed, args.threads, args.current_only),
                                 (1000, 42, 2, True))
                if options == ["--layout-refine"]:
                    self.assertEqual(args.postprocess, list(FEATURES))
                    self.assertTrue(args.cell_ocr and args.character_ocr)
                    self.assertIsNone(args.reuse_cache)

    def test_reject_ignored_or_incomplete_switches(self):
        for options in (["study", "--layout-refine"], ["all", "--reuse-cache", "raw"],
                        ["all", "--layout-refine", "--reuse-cache", "raw", "cell"],
                        ["all", "--character-ocr", "--threads", "0"]):
            with self.subTest(options=options), patch("sys.argv", ["run_benchmark.py", *options]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                runner.main()
            self.assertEqual(error.exception.code, 2)

    def test_both_candidate_workers_receive_requested_threads(self):
        for stage in ("cell", "character"):
            with patch.object(enhanced.subprocess, "run") as run:
                enhanced.run_candidate_worker(stage, "manifest", "tables", "dest", 2)
                command = run.call_args.args[0]
                self.assertIn(str(runner.ROOT / (stage + "_ocr.py")), command)
                self.assertEqual(command[command.index("--threads") + 1], "2")
                self.assertTrue(run.call_args.kwargs["check"])


class EnhancedRun(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "fresh"
        image, xml = self.root / "a.jpg", self.root / "a.xml"
        Image.new("RGB", (100, 60), "white").save(image)
        objects = [("table", 0, 60), ("table column", 0, 60),
                   ("table row", 0, 30), ("table row", 30, 60)]
        xml.write_text("<annotation>" + "".join(
            f"<object><name>{label}</name><bndbox><xmin>0</xmin><ymin>{top}</ymin>"
            f"<xmax>100</xmax><ymax>{bottom}</ymax></bndbox></object>"
            for label, top, bottom in objects) + "</annotation>", encoding="utf-8")
        self.objects = [dict(label=label, score=.99, bbox=[0, top, 100, bottom])
                        for label, top, bottom in objects]
        self.tokens = [dict(text=text, bbox=[5, 5+30*i, 40, 20+30*i], confidence=.99,
                            block_num=0, line_num=i, span_num=0)
                       for i, text in enumerate(("Alpha", "42"))]
        self.samples = [dict(index=i, id=name, image=str(image), image_sha256=sha(image),
                             xml=str(xml), xml_sha256=sha(xml)) for i, name in enumerate(("a", "b"), 1)]

    def prepare(self, args):
        write_json(args.out / "manifest.json", {"samples": self.samples, "count": 2, "seed": 42})

    def words(self, args):
        files = {}
        for name in ("a", "b"):
            path = args.out / "words" / (name + ".json")
            write_json(path, self.tokens)
            files[name] = sha(path)
        write_json(args.out / "words-provenance.json",
                   {"archive_sha256": runner.WORDS_SHA256, "files": files})

    def predict(self, args):
        self.assertTrue(args.current_only)
        self.assertEqual(args.threads, 2)
        write_json(args.out / "predict-config.json",
                   {"manifest_sha256": sha(args.out / "manifest.json"), "threshold": .5})
        for name in ("a", "b"):
            current = {"objects": self.objects} if name == "a" else {"error": "No detection"}
            write_json(args.out / "predictions" / (name + ".json"),
                       {"id": name, "image_size": [100, 60], "current": current})

    def ocr(self, args):
        self.assertEqual(args.threads, 2)
        write_json(args.out / "ocr-config.json",
                   {"manifest_sha256": sha(args.out / "manifest.json"), "scale": 2.})
        for name in ("a", "b"):
            write_json(args.out / "ocr" / (name + ".json"),
                       {"id": name, "image_size": [100, 60], "tokens": self.tokens})

    def worker(self, stage, manifest, tables, dest, threads):
        self.assertEqual(threads, 2)
        self.assertEqual(read_json(manifest)["samples"], self.samples[:1])
        table = read_json(tables / "a.json")["table"]
        write_json(dest / "config.json", {"manifest_sha256": sha(manifest)})
        write_json(dest / "a.json", {"id": "a", "image_sha256": self.samples[0]["image_sha256"],
                                     "table_sha256": table_digest(table),
                                     "candidates" if stage == "cell" else "rows": []})

    def execute(self, out, *options):
        argv = ["run_benchmark.py", "all", "--layout-refine", "--threads", "2", "--count", "2",
                "--out", str(out), *map(str, options)]
        with patch("sys.argv", argv), patch.object(enhanced, "prepare", self.prepare), \
                patch.object(enhanced, "ProcessPoolExecutor", ThreadPoolExecutor), \
                patch.object(enhanced, "emit"):
            runner.main()

    def test_interrupted_run_can_resume_but_cannot_mix_settings_or_overwrite_a_report(self):
        with patch.multiple(enhanced, words=self.words, predict=self.predict, ocr=self.ocr,
                            run_candidate_worker=self.worker):
            with patch.object(enhanced, "ocr", side_effect=RuntimeError("interrupted")), \
                    self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.execute(self.out)
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                self.execute(self.out, "--threads", "3")
            self.execute(self.out)
            with self.assertRaisesRegex(ValueError, "new --out"):
                self.execute(self.out)

    def test_validation_scores_original_on_the_same_reference_including_failures(self):
        def candidates(stage, manifest, tables, dest, args, size):
            self.assertEqual(size, 1)
            self.worker(stage, manifest, tables, dest, args.threads)

        def predict(command, **kwargs):
            self.assertIn("--current-only", command)
            self.predict(SimpleNamespace(out=self.out, current_only=True, threads=2))

        with patch("sys.argv", ["run_benchmark.py", "validation", "--threads", "2",
                                 "--count", "2", "--out", str(self.out)]), \
                patch.multiple(enhanced, prepare=self.prepare, words=self.words, ocr=self.ocr,
                               ProcessPoolExecutor=ThreadPoolExecutor, validation_candidates=candidates), \
                patch.object(enhanced.subprocess, "run", side_effect=predict):
            runner.main()
        summary = read_json(self.out / "summary.json")
        self.assertEqual(summary["original"]["cell_match"], .5)
        self.assertEqual(summary["all"]["cell_match"], .5)
        self.assertEqual(summary["paired"]["ci95_pp"], [0., 0.])
        self.assertIn("original_cell_match", (self.out / "metrics.csv").read_text(encoding="utf-8-sig"))

    def test_validation_partitions_cover_each_crop_once(self):
        with patch.object(enhanced, "run_candidate_worker") as worker:
            args = SimpleNamespace(threads=2, workers=3)
            enhanced.validation_candidates("character", "manifest", "tables", "dest", args, 11)
        self.assertEqual(worker.call_args_list[0].args[5:], ("--count", "1"))
        indices = [1]
        for call in worker.call_args_list[1:]:
            start, count = int(call.args[6]), int(call.args[8])
            indices.extend(range(start, start+count))
        self.assertEqual(sorted(indices), list(range(1, 12)))

    def test_final_pair_keeps_failed_table_and_exports_real_cell_differences(self):
        from tatr_ocr import final_benchmark as run, final_evaluation as evaluation
        from tatr_ocr.final_results import validate

        def prepare(args):
            write_json(self.out / "manifest.json", {"samples": self.samples, "count": 2, "split": "test",
                                                     "seed": args.seed, "overlap_articles": 0})

        def predict(command, **kwargs):
            self.assertIn("--current-only", command)
            self.predict(SimpleNamespace(out=self.out, current_only=True, threads=2))
            for sample in self.samples:
                path = self.out / "predictions" / (sample["id"] + ".json")
                data = read_json(path)
                data["current"]["seconds"] = 0.25
                write_json(path, data)

        def candidates(stage, manifest, tables, dest, args, size):
            self.assertEqual(size, 1)
            self.worker(stage, manifest, tables, dest, args.threads)
            path = dest / "a.json"
            data = dict(read_json(path), seconds=1.)
            write_json(path, data)

        def ocr(args):
            self.ocr(args)
            for sample in self.samples:
                path = self.out / "ocr" / (sample["id"] + ".json")
                write_json(path, dict(read_json(path), seconds=.75))

        args = ["run_benchmark.py", "final-test", "--count", "2", "--out", str(self.out)]
        with patch("sys.argv", args), patch.multiple(run, prepare=prepare, ocr=ocr, words=self.words), \
                patch.object(run.subprocess, "run", side_effect=predict), \
                patch.multiple(evaluation, ProcessPoolExecutor=ThreadPoolExecutor, validation_candidates=candidates):
            runner.main()
            with self.assertRaisesRegex(ValueError, "already complete"):
                runner.main()
        summary = read_json(self.out / "summary.json")
        for key in ("original", "latest"):
            scores = summary[key]["all"]
            self.assertEqual((scores["matched_cells"], scores["reference_cells"], scores["failures"]), (2, 4, 1))
            self.assertEqual((scores["cell_match"], scores["acc_con"]), (.5, .5))
        self.assertEqual(summary["paired"]["all"]["cell_ci95"]["delta_pp"], [0., 0.])
        self.assertTrue((self.out / "cases/b/index.html").exists())
        self.assertTrue((self.out / "cases/b/differences.csv").exists())
        self.assertIn("50.00%", (self.out / "测试结果.html").read_text(encoding="utf-8"))
        rows = [read_json(self.out / "records" / (s["id"] + ".json")) for s in self.samples]
        self.assertAlmostEqual(rows[0]["original"]["seconds"], 1+rows[0]["seconds"]["original_fusion"])
        self.assertGreaterEqual(rows[0]["latest"]["seconds"], 3.)
        manifest = read_json(self.out / "manifest.json")
        with self.assertRaisesRegex(ValueError, "manifest order"):
            validate(rows[::-1], manifest)
        rows[0]["latest"]["cell_scores"]["reference_cells"] += 1
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            validate(rows, manifest)

    def test_full_run_and_replay_score_every_table_without_old_scores(self):
        with patch.multiple(enhanced, words=self.words, predict=self.predict, ocr=self.ocr,
                            run_candidate_worker=self.worker):
            self.execute(self.out)
        summary = read_json(self.out / "summary.json")["all"]
        self.assertEqual((summary["num_tables"], summary["failures"], summary["acc_con"]), (2, 1, .5))
        self.assertEqual((summary["reference_cells"], summary["matched_cells"], summary["cell_match"]),
                         (4, 2, .5))
        original = read_json(self.out / "combined/a.json")
        self.assertIn("layout_refinement", original["table"])
        self.assertIn("character_ocr", original["table"])
        self.assertIn("cell_ocr", original["table"])
        self.assertIn("50.00%", (self.out / "测试结果.html").read_text(encoding="utf-8"))
        write_json(self.out / "combined/a.json", {"metrics": {"acc_con": 0}})
        replay = self.root / "replay"
        caches = ["--reuse-cache", self.out, self.out / "cell-candidates", self.out / "character-candidates"]
        with patch.object(enhanced, "run_candidate_worker", side_effect=AssertionError):
            self.execute(replay, *caches)
        self.assertEqual(read_json(replay / "combined/a.json"), original)
        self.assertEqual(read_json(replay / "summary.json")["all"], summary)
        with self.assertRaisesRegex(ValueError, "new --out"):
            self.execute(replay, *caches)
        path = self.out / "character-candidates/a.json"
        write_json(path, dict(read_json(path), table_sha256="changed"))
        with self.assertRaisesRegex(ValueError, "Stale candidates"):
            self.execute(self.root / "bad", *caches)
        self.assertFalse((self.root / "bad/summary.json").exists())


if __name__ == "__main__":
    unittest.main()
