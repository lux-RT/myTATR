"""Regression tests for the independent OCR and span-preserving reconciliation."""
import unittest
from pathlib import Path

import numpy as np

from specialist_fusion import _choose, _word_vote, correspond, match_boxes
from specialist_glyphs import CLASSES, DIMS, Reader, separate
from specialist_strokes import revise
from specialist_style import propose
from specialist_quotes import infer, load, review

ROOT = Path(__file__).resolve().parents[1]


def token(value, confidence=.99):
    return {"text": value, "confidence": confidence}


def grid(*values):
    return {"cells": [dict(text=s, row_nums=[0], column_nums=[j]) for j, s in enumerate(values)]}


class SpecialistTests(unittest.TestCase):
    def test_quote_shapes_are_normalized(self):
        model = load(ROOT/"specialist_model"/"quotes.json")
        x = np.empty((4, 73), dtype=np.float32)
        x.fill(.5)
        p = infer(model, x)
        self.assertEqual(p.shape, (4, 3))
        np.testing.assert_allclose(p.sum(1), 1., rtol=1e-5)

    def test_straight_quote_needs_ink(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("Requires the OCR environment")
        white = np.full((12, 32), 255, dtype=np.uint8)
        self.assertEqual(review("a's", "a’s", [0, 0, 32, 12], [], white, None), "a's")

    def test_dash_component_inside_number(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("Requires the OCR environment")
        from specialist_strokes import locate
        buf = np.full((12, 22), 255, dtype=np.uint8)
        buf[2:10, 2:6] = 0
        buf[5:6, 8:13] = 0
        buf[2:10, 16:20] = 0
        self.assertEqual(locate(buf, [0, 0, 22, 12], "2-9", 8)[0][0], 1)
        self.assertEqual(locate(buf, [0, 0, 22, 12], "2-9-7", 8), [])

    def test_sign_is_not_interval(self):
        values = np.eye(len(CLASSES))
        minus = values[CLASSES.index("−")]
        self.assertEqual(revise("-0.67", [(0, minus)]), "−0.67")
        self.assertEqual(revise("1-9", [(1, minus)]), "1-9")
        self.assertEqual(revise("-3", [(0, values[CLASSES.index("–")])]), "-3")

    def test_contextual_forms(self):
        terms = {"qaa": ["’", 91, 100], "um2": ["2", 320, 320], "wI": ["l", 200, 200]}
        self.assertEqual(propose("John's 1.24 m²", terms), "John’s 1.24 m2")
        self.assertEqual(propose("5' 1.5", terms), "5' 1.5")
        self.assertEqual(propose("80°C", {}), "80°C")

    def test_candidate_coverage_does_not_claim_accuracy(self):
        from specialist_score import coverage
        gold = [{"row_nums": [0], "column_nums": [0], "cell_text": "A+", "bbox": [0, 0, 10, 10]}]
        approx = [dict(token("A"), bbox=[0, 0, 10, 10])]
        close = grid("A +")["cells"]
        result = coverage(gold, [approx], [close])
        self.assertEqual(result, dict(ocr_pool=0, no_candidate=1, content_pool=0, body_pool=1))

    def test_one_to_one_overlap(self):
        box = {"bbox": [0, 0, 10, 10]}
        other = {"bbox": [12, 0, 30, 10]}
        self.assertEqual(match_boxes([box], [box, box, other]), ({0: 0}, {2}))
        self.assertEqual(match_boxes([box], [{"bbox": [0, 0, 20, 10]}]), ({}, set()))
        self.assertEqual(match_boxes([], [other]), ({}, {0}))

    def test_gap_transfer(self):
        self.assertEqual(correspond(" − 2\n x\t3", "-2×3"), " - 2\n ×\t3")
        with self.assertRaises(ValueError):
            correspond("11.2", "1.2")

    def test_lexicon_requires_same_context(self):
        terms = {"total": 56}
        self.assertTrue(_word_vote("totaI 7", "total 7", terms))
        self.assertFalse(_word_vote("totaI 7", "total 1", terms))
        self.assertFalse(_word_vote("totaI", "total", dict(terms, totaI=42)))

    def test_digit_change_is_vetoed(self):
        first, other = token("0.101", .5), token("0.107")
        logits = np.eye(len(CLASSES))[[CLASSES.index(x) for x in other["text"]]]
        for options in ([], list(logits)):
            self.assertEqual(_choose(first, other, options, options, None, None, {}),
                             ("0.101", None, []))

    def test_minus_needs_position_and_pixels(self):
        def read(value):
            glyphs = np.eye(len(CLASSES))[[CLASSES.index(c) for c in value.replace("-", "−")]]
            return _choose(token(value), None, list(glyphs), [], None, None, {})
        self.assertEqual(read("-2")[:2], ("−2", "trained_glyph"))
        self.assertEqual(read("1-2")[:2], ("1-2", None))

    def test_refuse_unaligned_ink(self):
        img = np.full((8, 18), 255, dtype=np.uint8)
        img[2:7, 3:7] = 0
        img[2:7, 9:13] = 0
        self.assertEqual(len(separate(img, [0, 0, 18, 8], "11", 8)), 2)
        self.assertEqual(separate(img, [0, 0, 18, 8], "1", 8), [])
        img[3:4, 6:10] = 0
        self.assertEqual(separate(img, [0, 0, 18, 8], "11", 8), [])

    def test_preserve_rechecks_and_spacing(self):
        from run_specialist import reconcile
        initial = grid("1-2", "teat", "", "3")
        previous = grid("1 - 2", "text", "", "4")
        update = grid("1–2", "test", "—", "3")
        update["cells"].reverse()
        final, changes = reconcile(initial, previous, update)
        self.assertEqual([c["text"] for c in final["cells"]], ["1 – 2", "text", "—", "4"])
        self.assertEqual([c["index"] for c in changes], [0, 2])
        self.assertEqual(previous["cells"][0]["text"], "1 - 2")

    def test_abort_on_changed_spans(self):
        from run_specialist import reconcile
        with self.assertRaises(ValueError):
            reconcile(grid("a", "b"), grid("a", "b"), grid("a b"))

    def test_published_model(self):
        r = Reader(ROOT/"specialist_model"/"glyph-reader.npz")
        self.assertEqual(r.predict([]), [])
        probs = r.predict(np.zeros((3, DIMS), dtype=np.uint8))
        self.assertEqual(probs.shape, (3, len(CLASSES)))
        np.testing.assert_allclose(probs.sum(1), 1., rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
