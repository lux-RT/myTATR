import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from run_benchmark import write_json
from analyze_ablation import analyze


class PairedReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.files = self.folder / "metrics.csv"
        self.ids = ["PMC1_table_0", "PMC1_table_2", "PMC2_table_1", "PMC3_table_0"]
        write_json(self.folder / "config.json", {"split": "val", "count": 4})
        self.head = "id,category,arm,acc_con,grits_top,grits_con,grits_loc,overlaps,holes,error\n"
        self.rows = []
        for name in self.ids:
            for arm in "ABCDEF":
                exact = int(arm in "CF")
                self.rows.append(f"{name},simple,{arm},{exact},1,{.75 + .25 * exact},.5,0,0,\n")

    def report(self):
        return analyze(self.folder, 1)

    def test_all_rows_preserved_and_shared_articles_identified(self):
        self.files.write_text(self.head + "".join(self.rows), encoding="utf-8")
        result = self.report()
        self.assertEqual(result["all"]["tables"], 4)
        self.assertEqual(result["after_prefix"]["tables"], 3)
        self.assertEqual(result["other_articles"]["tables"], 2)
        self.assertEqual(result["other_articles"]["groups"]["F"]["gained"], 2)
        self.assertEqual(result["other_articles"]["groups"]["F"]["lost"], 0)
        self.assertEqual(result["other_articles"]["paired_ci95"]["grits_con"], [.25, .25])

    def test_reject_missing_arm_duplicate_arm_or_changed_boundary_text(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1],
                     [self.rows[0], self.rows[1].replace(",0.75,", ",0.8,"), *self.rows[2:]]):
            with self.subTest(records=len(rows)):
                self.files.write_text(self.head + "".join(rows), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.report()
