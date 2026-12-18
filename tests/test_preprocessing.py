"""Regression cases for the image-only ablation and its raw OCR measurements."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np

from preprocess_ocr import adaptive_arm, recognize, regions, transform
from tatr_ocr.preprocessing_metrics import group_by_reference, hit_counts, raw_metrics


def cell(col, text):
    return {"row_nums": [0], "column_nums": [col], "cell_text": text,
            "bbox": [col*20, 10, col*20+20, 20]}


def token(x, text):
    return {"text": text, "bbox": [x, 12, x+6, 18]}


class ReadingMetrics(unittest.TestCase):
    def test_ignore_whitespace_but_retain_signs_order_and_case(self):
        gold = [cell(1, "− 5"), cell(0, "A*")]
        tokens = [token(30, "5"), token(6, "*"), token(23, "−"), token(0, "A")]
        self.assertEqual(raw_metrics(gold, tokens)["ocr_exact"], 1)
        tokens[2]["text"] = "-"
        m = raw_metrics(gold, tokens)
        self.assertEqual((m["ocr_exact"], m["symbol_missing"], m["symbol_extra"]), (0, 1, 1))
        tokens[2]["text"] = "−"
        tokens[3]["text"] = "a"
        self.assertEqual(raw_metrics(gold, tokens)["ocr_exact"], 0)

    def test_counts_cannot_detect_wrong_order_or_wrong_cell(self):
        gold = [cell(0, "34"), cell(1, "a")]
        for toks in ([token(2, "43"), token(22, "a")], [token(22, "34"), token(2, "a")]):
            m = raw_metrics(gold, toks)
            self.assertEqual((m["ocr_covered"], m["ocr_stream_exact"], m["ocr_exact"]), (1, 0, 0))

    def test_one_crossing_box_does_not_count_twice(self):
        m = raw_metrics([cell(0, "12"), cell(1, "34")],
                        [{"text": "12 34", "bbox": [3, 10, 35, 20]}])
        self.assertEqual((m["ocr_stream_exact"], m["ocr_exact"]), (1, 0))

    def test_caption_can_mask_deficit_only_in_legacy_diagnostic(self):
        m = raw_metrics([cell(0, "3**")], [token(2, "3*"), token(35, "*")])
        self.assertEqual(m["symbol_missing"], 1)
        self.assertEqual(m["symbol_deficit"], 0)
        self.assertEqual(m["ocr_exact"], 0)
        self.assertEqual(m["ocr_covered"], 1)

    def test_empty_boxes_and_unexpected_content_in_blank_cell(self):
        gold = [cell(0, "a"), cell(1, "")]
        self.assertEqual(group_by_reference(gold, []), ["", ""])
        m = raw_metrics(gold, [token(0, "a"), token(23, "*")])
        self.assertEqual((m["ocr_exact"], m["symbol_extra"], m["ocr_exact_cells"]), (0, 1, 1))

    def test_threshold_is_ocr_area_not_cell_area(self):
        gold = [cell(0, "a")]
        box = {"text": "a", "bbox": [18, 12, 28, 18]}
        self.assertEqual(group_by_reference(gold, [box]), ["a"])
        self.assertEqual(group_by_reference(gold, [box], .21), [""])
        with self.assertRaises(ValueError):
            group_by_reference(gold, [token(float("nan"), "a")])

    def test_final_match_retains_whitespace_and_merged_spans(self):
        gold = [dict(cell(0, "1 2"), column_nums=[0, 1]), cell(2, "4")]
        old = [dict(gold[0], cell_text="12"), gold[1]]
        result = hit_counts(gold, [gold[0], cell(1, "4")], old)
        self.assertEqual(result, dict(reference_cells=2, matched_cells=1, fixed=1, broken=1))

    def test_ownership_bands(self):
        self.assertEqual(regions(320, "strips"), [(0, 320, 0, 320)])
        self.assertEqual(regions(401, "strips"), [(0, 232, 0, 200), (168, 401, 200, 401)])
        self.assertEqual(regions(401, "x2"), [(0, 401, 0, 401)])


@unittest.skipUnless(find_spec("cv2"), "Run pixel tests in the OCR environment")
class PixelInputs(unittest.TestCase):
    def test_image_shape_and_no_mutation(self):
        rgb = np.arange(15*13*3, dtype=np.uint8).reshape(15, 13, 3)
        saved = rgb.copy()
        for name, zoom in [("native", 1), ("x2", 2), ("x3", 3), ("sharp", 2), ("clahe", 2)]:
            view = transform(rgb, name)
            self.assertEqual(view.shape, (15*zoom, 13*zoom, 3))
            self.assertEqual(view.dtype, np.uint8)
        self.assertTrue(np.array_equal(saved, rgb))
        self.assertTrue(np.array_equal(saved, transform(rgb, "native")))
        self.assertFalse(np.array_equal(transform(rgb, "sharp"), transform(rgb, "x2")))

    def test_adaptive_decision_uses_image_only(self):
        image = np.full((48, 200, 3), 255, np.uint8)
        self.assertEqual(adaptive_arm(image), "x2")
        for height, expected in [(6, "x3"), (8, "x2"), (9, "native")]:
            for x in range(8, 180, 12):
                image[5:5+height, x:x+4] = 0
            self.assertEqual(adaptive_arm(image), expected)

    def test_strips_return_to_original_space_once_at_seam(self):
        calls = []

        def engine(img, use_cls):
            self.assertFalse(use_cls)
            calls.append(img.shape)
            # Center y=200 appears in both overlapping windows at scale 2.
            y = 400 if len(calls) == 1 else 64
            return SimpleNamespace(boxes=[[[2, y-8], [14, y-8], [14, y+8], [2, y+8]]],
                                   txts=["±"], scores=[.98])

        rows = recognize(np.zeros((400, 50, 3), np.uint8), "strips", engine)
        self.assertEqual(calls, [(464, 100, 3)]*2)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["bbox"], [1., 196., 7., 204.])
        self.assertEqual(rows[0]["line_num"], 0)


if __name__ == "__main__":
    unittest.main()
