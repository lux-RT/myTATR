"""Recompute published counts from per-table artifacts, without any models."""
import csv
import unittest

from run_benchmark import ROOT, read_json, sha
from tatr_ocr.benchmark import METRICS
from tatr_ocr.cell_metrics import rates
from tatr_ocr.paired_cells import INTERVENTIONS, PAIRS
from tatr_ocr.validation import article


DOCS = ROOT / "docs"
RESULTS = DOCS / "cell-ablation"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class PublishedCellEvidence(unittest.TestCase):
    def test_regression_scores_and_all_contrasts(self):
        summary = read_json(RESULTS / "summary.json")
        for name, digest in summary["sha256"].items():
            self.assertEqual(sha(RESULTS / name), digest)
        data = rows(RESULTS / "tables.csv")
        ids = [s["id"] for s in read_json(DOCS / "benchmark-1000/manifest.json")["samples"]]
        self.assertEqual([r["id"] for r in data], ids)
        self.assertEqual(len(set(ids)), 1000)
        gold = sum(int(r["reference_cells"]) for r in data)
        for key, aggregate in summary["arms"].items():
            matched = sum(int(r[key + "_matched"]) for r in data)
            predicted = sum(int(r[key + "_predicted"]) for r in data)
            self.assertEqual(aggregate, rates(matched, gold, predicted))
        for label, before, after in PAIRS:
            change = summary["comparisons"][label]
            net = sum(int(r[after + "_matched"])-int(r[before + "_matched"]) for r in data)
            self.assertEqual(net, change["fixed"]-change["broken"])
            self.assertAlmostEqual(change["delta_pp"], 100*net/gold)
            if label in INTERVENTIONS:
                self.assertEqual(after, "nine")
                self.assertLessEqual(change["bonferroni_pp"][0], change["ci95_pp"][0])
                self.assertGreaterEqual(change["bonferroni_pp"][1], change["ci95_pp"][1])
        for key, source, arm in (("original", "benchmark-1000/current-metrics.csv", None),
                                 ("nine", "character-ocr/regression/metrics.csv", "beam"),
                                 ("layout", "layout-refinement/regression/metrics.csv", "combined")):
            baseline = [r for r in rows(DOCS / source) if r.get("arm") == arm]
            for row, old in zip(data, baseline, strict=True):
                self.assertEqual(row["id"], old["id"])
                for m in METRICS:
                    self.assertAlmostEqual(float(row[key + "_" + m]), float(old[m]), places=12)

    def test_validation_is_article_disjoint_and_uses_the_same_reference(self):
        data = rows(RESULTS / "validation-metrics.csv")
        summary = read_json(RESULTS / "validation-summary.json")
        manifest = read_json(RESULTS / "validation-manifest.json")
        self.assertEqual(manifest["split"], "val")
        self.assertEqual([r["id"] for r in data], [s["id"] for s in manifest["samples"]])
        papers = {article(r["id"]) for r in data}
        self.assertEqual(len(papers), 1000)
        prior = {article(s["id"]) for path in ("benchmark-1000", "postprocessing/validation")
                 for s in read_json(DOCS / path / "manifest.json")["samples"]}
        prior.update(article(r["id"]) for r in rows(DOCS / "layout-refinement/holdout/metrics.csv"))
        prior.update(article(s["source_file"]) for s in read_json(ROOT / "sample_images/manifest.json")["samples"])
        self.assertFalse(papers & prior)
        self.assertEqual(len(prior), manifest["excluded_articles"])
        self.assertTrue(all(r["reference_cells"] == r["original_reference_cells"] for r in data))
        for prefix, section in (("", "all"), ("original_", "original")):
            gold, matched, predicted = (sum(int(r[prefix + field]) for r in data)
                                        for field in ("reference_cells", "matched_cells", "predicted_cells"))
            for key, value in rates(matched, gold, predicted).items():
                self.assertEqual(summary[section][key], value)
