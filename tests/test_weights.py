from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_benchmark import write_json
from compare_weights import compare


class WeightStudyTests(unittest.TestCase):
    def test_cannot_choose_weights_on_test_data(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "manifest.json", {"split": "test"})
            with self.assertRaisesRegex(ValueError, "validation"):
                compare(root, 1)

    def test_cannot_silently_reduce_validation_count(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "manifest.json", {"split": "val", "count": 2, "samples": []})
            with self.assertRaises(ValueError):
                compare(root, 3)
