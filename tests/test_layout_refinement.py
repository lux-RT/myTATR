from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

from review_character_changes import changes, write_review
from run_layout_benchmark import diagnose
from run_table_ocr import build_parser
from tatr_ocr.layout_refinement import refine_layout


def cell(text, box, col, *, row=0, indices=(), local=None):
    result = {"text": text, "bbox": box, "column_nums": [col], "row_nums": [row],
              "token_indices": list(indices), "ocr_confidence": .99}
    if local is not None:
        result["second_pass"] = {"local": local, "local_confidence": .96}
    return result


class Crossing(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (120, 40), 255)
        self.tokens = [{"text": "Example 100", "bbox": [0, 0, 100, 12]}]
        self.table = {"cells": [cell("Example 100", [0, 0, 70, 15], 0, indices=[0], local="Example"),
                                cell("100", [70, 0, 100, 15], 1, local="100")]}

    def test_split_reattributes_both_fragments_without_changing_inputs(self):
        saved = deepcopy((self.table, self.tokens))
        result = refine_layout(self.table, self.tokens, self.image)
        self.assertEqual(saved, (self.table, self.tokens))
        self.assertEqual(result["split_token_indices"], [0])
        self.assertEqual([c["text"] for c in result["cells"]], ["Example", "100"])
        first, last = [c["token_fragments"][0] for c in result["cells"]]
        self.assertEqual(first["bbox"], [0, 0, 70, 12])
        self.assertEqual(last["bbox"], [70, 0, 100, 12])
        self.assertEqual(result["layout_refinement"]["changed"], 1)
        self.assertEqual(refine_layout(self.table, self.tokens, self.image, split=False)["cells"],
                         self.table["cells"])

    def test_requires_geometry_local_text_and_unoccupied_slot(self):
        for what in ("boundary", "conflict", "row", "occupied", "weak", "different", "fragment"):
            with self.subTest(what):
                source, target = deepcopy(self.table["cells"])
                if what == "boundary":
                    target["bbox"][0] = 99
                elif what == "conflict":
                    target["text"] = "110"
                elif what == "row":
                    target["row_nums"] = [0, 1]
                elif what == "occupied":
                    target["token_indices"] = [0]
                elif what == "weak":
                    source["second_pass"]["local_confidence"] = .6
                elif what == "different":
                    source["second_pass"]["local"] = "Exam"
                else:
                    source["token_fragments"] = [{"source_index": 0}]
                result = refine_layout({"cells": [source, target]}, self.tokens, self.image)
                self.assertEqual(result["layout_refinement"]["changed"], 0)

    def test_number_must_come_from_source_and_have_peer_evidence(self):
        tokens = [{"text": "1 Example", "bbox": [0, 0, 80, 10]}]
        target = cell("", [0, 0, 10, 10], 0, local="I")
        source = cell("1 Example", [10, 0, 80, 10], 1, indices=[0], local="Example")
        cells = [target, source]
        self.assertEqual(refine_layout({"cells": cells}, tokens, self.image)["cells"], cells)
        for r in (1, 2):
            cells.append(cell(str(r+1), [0, 10*r, 10, 10*r+10], 0, row=r))
        result = refine_layout({"cells": cells}, tokens, self.image)
        self.assertEqual([c["text"] for c in result["cells"]], ["1", "Example", "2", "3"])
        self.assertEqual(result["layout_refinement"]["changed"], 2)
        self.assertEqual(result["cells"][0]["token_fragments"][0]["bbox"], [0, 0, 10, 10])
        cells[-1]["text"] = "8"
        self.assertEqual(refine_layout({"cells": cells}, tokens, self.image)["cells"], cells)


class WordGaps(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("L", (60, 40), 255)
        draw = ImageDraw.Draw(self.image)
        for x in (2, 14, 26):
            draw.rectangle((x, 2, x+6, 11), fill=0)
        self.tokens = [{"text": "4±8", "bbox": [0, 0, 34, 14]}]
        self.table = {"cells": [cell("4±8", [0, 0, 34, 14], 0, indices=[0]),
                                cell("2 ± 5", [0, 16, 34, 30], 0, row=1)]}

    def test_spacing_uses_ink_and_same_table_style(self):
        result = refine_layout(self.table, self.tokens, self.image)
        self.assertEqual(result["cells"][0]["text"], "4 ± 8")
        self.assertEqual(result["layout_refinement"]["decisions"], {"gap": 1})
        blank = Image.new("L", self.image.size, color=255)
        self.assertEqual(refine_layout(self.table, self.tokens, blank)["cells"], self.table["cells"])
        self.assertEqual(refine_layout(self.table, self.tokens, self.image, spacing=False)["cells"],
                         self.table["cells"])
        self.table["cells"][1]["text"] = "2±5"
        self.assertEqual(refine_layout(self.table, self.tokens, self.image)["cells"], self.table["cells"])

    def test_leave_other_characters_untouched(self):
        self.tokens[0]["text"] = "4±9"
        self.assertEqual(refine_layout(self.table, self.tokens, self.image)["cells"], self.table["cells"])

    def test_wrap_needs_a_matching_local_read(self):
        for local in ("Line one", "Line one two"):
            entry = cell("Line one\ntwo", [0, 0, 40, 40], 0, local=local)
            result = refine_layout({"cells": [entry]}, [], self.image)
            self.assertEqual(result["cells"][0]["text"], local if local.endswith("two") else entry["text"])

    def test_diagnostics_and_review_select_only_new_stage(self):
        self.assertFalse(build_parser().parse_args([]).layout_refine)
        self.assertTrue(build_parser().parse_args(["--layout-refine"]).layout_refine)
        self.table["cells"][1]["character_review"] = {"before": "2±5", "reason": "spacing"}
        new = refine_layout(self.table, self.tokens, self.image)
        truth = [dict(c, cell_text=c["text"]) for c in new["cells"]]
        kind, counts = diagnose(truth, self.tokens, self.table["cells"], new["cells"])
        self.assertEqual((kind, counts["fixed"], counts["one_token_whitespace"]), ("whitespace", 1, 1))
        truth[0]["cell_text"] = "4 ± 9"
        self.assertEqual(diagnose(truth, self.tokens, self.table["cells"], new["cells"])[0],
                         "character_shortage")
        self.assertEqual(diagnose(truth[:1], self.tokens, self.table["cells"], new["cells"])[0],
                         "structure")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.png"
            self.image.save(path)
            rows = changes(path, "test", new, layout=True)
            totals = write_review(path.with_suffix(".html"), rows, layout=True)
            self.assertEqual((totals["all"], totals["space"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
