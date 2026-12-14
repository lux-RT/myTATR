import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

import run_benchmark as runner
from run_table_ocr import build_parser
from tatr_ocr.ablation import run_ablation


class AblationTests(unittest.TestCase):
    def test_reuse_grids_keeps_strict_scores_when_only_text_or_reference_changes(self):
        from tatr_ocr.benchmark import score_cells
        a = dict(row_nums=[0], column_nums=[0], bbox=[0, 0, 40, 10], cell_text="ABC")
        b = {**a, "cell_text": "A BC"}
        c = {**b, "bbox": [0, 0, 20, 10]}
        for truth, prediction in ((a, a), (a, b), (a, c), (b, c), (c, c), (a, a)):
            cached = score_cells([truth], [prediction], reuse_grids=True)
            self.assertEqual(cached, score_cells([truth], [prediction]))

    def test_default_and_opt_in_cli(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args([]).postprocess, [])
        self.assertEqual(parser.parse_args(["--postprocess", "boundary", "text"]).postprocess,
                         ["boundary", "text"])

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name) / "validation"
        self.out = Path(directory.name) / "experiments"
        self.cache.mkdir()

    def populate(self):
        objects = [dict(label="table", score=.99, bbox=[0, 0, 100, 30]),
                   dict(label="table row", score=.99, bbox=[0, 0, 100, 30]),
                   dict(label="table column", score=.99, bbox=[0, 0, 100, 30])]
        xml = self.cache / "a.xml"
        tag = "<object><name>{}</name><bndbox><xmin>0</xmin><ymin>0</ymin>" \
              "<xmax>100</xmax><ymax>30</ymax></bndbox></object>"
        xml.write_text("<annotation>" + "".join(tag.format(o["label"]) for o in objects)
                       + "</annotation>", encoding="utf-8")
        image = self.cache / "a.jpg"
        Image.new("RGB", (100, 30), "white").save(image)
        sample = dict(index=1, id="a", image=str(image), xml=str(xml),
                      image_sha256=runner.sha(image), xml_sha256=runner.sha(xml))
        manifest = self.cache / "manifest.json"
        runner.write_json(manifest, dict(samples=[sample], count=1, seed=42, split="val", population=94959))
        for stage in ("predict", "ocr"):
            runner.write_json(self.cache / f"{stage}-config.json", dict(manifest_sha256=runner.sha(manifest)))
        runner.write_json(self.cache / "predictions/a.json",
                          dict(id="a", image_size=[100, 30], current=dict(objects=objects, error=None)))
        tokens = [dict(bbox=[10, 2, 30, 11], text="Alpha", block_num=0, line_num=0, span_num=0, confidence=.99),
                  dict(bbox=[10, 12, 30, 22], text="Beta", block_num=0, line_num=1, span_num=0, confidence=.99)]
        runner.write_json(self.cache / "words/a.json", tokens)
        runner.write_json(self.cache / "ocr/a.json", dict(id="a", image_size=[100, 30], tokens=tokens, error=None))
        runner.write_json(self.cache / "words-provenance.json",
                          dict(files={"a": runner.sha(self.cache / "words/a.json")}))

    def run_study(self):
        run_ablation(self.cache, self.out, workers=1)
        return runner.read_json(self.out / "summary.json")

    def test_same_reference_six_groups_and_strict_content_scores(self):
        self.populate()
        before = {f: runner.sha(f) for f in self.cache.rglob("*") if f.is_file()}
        groups = self.run_study()["groups"]
        self.assertEqual(set(groups), set("ABCDEF"))
        self.assertEqual([groups[key]["exact_tables"] for key in "ABCDEF"], [0, 0, 1, 0, 0, 1])
        self.assertLess(groups["A"]["grits_loc"], 1)
        self.assertEqual(groups["B"]["grits_loc"], 1)
        self.assertEqual(groups["B"]["grits_con"], groups["A"]["grits_con"])
        self.assertEqual(groups["C"]["grits_loc"], groups["A"]["grits_loc"])
        self.assertEqual(groups["F"]["grits_con"], 1)
        self.assertEqual(groups["F"]["grits_top"], 1)
        for ext in (".json", ".csv", ".html", "_overlay.png"):
            self.assertTrue((self.out / "combined" / ("a" + ext)).is_file())
        with (self.out / "metrics.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 6)
        self.assertEqual({f: runner.sha(f) for f in self.cache.rglob("*") if f.is_file()}, before)

    def test_cache_is_read_only_and_cannot_double_as_output(self):
        self.populate()
        for target in (self.cache, self.cache / "current", self.cache.parent):
            self.out = target
            with self.assertRaisesRegex(ValueError, "separate"):
                self.run_study()

    def test_do_not_resume_after_inputs_change(self):
        self.populate()
        self.run_study()
        record = self.out / "records/a.json"
        saved = runner.sha(record)
        self.run_study()
        self.assertEqual(runner.sha(record), saved)
        path = self.cache / "ocr/a.json"
        data = runner.read_json(path)
        data["tokens"][0]["text"] = "altered"
        runner.write_json(path, data)
        with self.assertRaises(ValueError):
            self.run_study()

    def test_reject_mismatched_ids_dimensions_and_word_provenance(self):
        for key, value in (("id", "wrong"), ("image_size", [200, 60]), ("words", [])):
            with self.subTest(key=key):
                self.populate()
                if key == "words":
                    runner.write_json(self.cache / "words/a.json", value)
                else:
                    path = self.cache / "ocr/a.json"
                    runner.write_json(path, {**runner.read_json(path), key: value})
                with self.assertRaises(ValueError):
                    self.run_study()

    def test_failed_ocr_is_zero_in_every_arm(self):
        self.populate()
        runner.write_json(self.cache / "ocr/a.json", dict(id="a", error="Timeout"))
        groups = self.run_study()["groups"]
        for group in groups.values():
            self.assertEqual(group["failures"], 1)
            self.assertEqual(group["num_tables"], 1)
            self.assertEqual(group["grits_con"], 0)
