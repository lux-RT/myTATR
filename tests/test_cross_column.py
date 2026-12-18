"""Cross-column regressions with cropped-line evidence and genuine raster gaps."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

from run_table_ocr import draw_overlay
from tatr_ocr.layout_refinement import refine_layout
from tatr_ocr.visualization import draw_cells


def line(text, bbox, confidence=.99):
    return dict(text=text, bbox=bbox, confidence=confidence)


def cell(col, text, indices, lines=()):
    entry = dict(row_nums=[0], column_nums=[col], bbox=[80*col, 0, 80*(col+1), 65],
                 token_indices=indices, text=text, ocr_confidence=.99)
    if lines:
        entry["second_pass"] = dict(local=" ".join(z["text"] for z in lines), lines=lines,
                                    local_confidence=min(z["confidence"] for z in lines))
    return entry


def picture(*tops):
    im = Image.new("L", (160, 65), 255)
    draw = ImageDraw.Draw(im)
    for y in tops:
        for x in (22, 92):
            draw.rectangle((x, y+2, x+45, y+9), fill=0)
    return im


class ColumnRecovery(unittest.TestCase):
    def setUp(self):
        self.image = picture(21)
        self.tokens = [line("Intro", [90, 2, 130, 14]), line("Mode two Set B (8)", [20, 21, 139, 33]),
                       line("Later", [90, 39, 136, 51]), line("More", [22, 39, 65, 51])]
        self.cells = [cell(0, "Mode two Set B (8) More", [1, 3]),
                      cell(1, "Intro\nLater", [0, 2], [line("Set B (8)", [92, 23, 138, 31])])]

    def test_transfer_one_line_into_an_occupied_neighbour_without_replacing_it(self):
        saved = deepcopy((self.cells, self.tokens))
        result = refine_layout({"cells": self.cells}, self.tokens, self.image)
        self.assertEqual([c["text"] for c in result["cells"]], ["Mode two More", "Intro Set B (8) Later"])
        self.assertEqual(result["split_token_indices"], [1])
        self.assertEqual(result["layout_refinement"]["changed"], 2)
        self.assertEqual(sorted(result["cells"][1]["token_indices"]), [0, 1, 2])
        a, b = [c["token_fragments"][0] for c in result["cells"]]
        self.assertEqual([a["text"], b["text"]], ["Mode two", "Set B (8)"])
        self.assertLess(a["bbox"][2], b["bbox"][0])
        self.assertEqual((self.cells, self.tokens), saved)
        self.assertEqual(refine_layout(result, self.tokens, self.image)["cells"], result["cells"])
        self.assertEqual(refine_layout({"cells": self.cells}, self.tokens, self.image,
                                       split=False)["cells"], self.cells)

    def test_no_overwrite_when_the_other_line_is_occupied_or_evidence_conflicts(self):
        for reason in ("weak", "wrong_line", "changed", "conflict", "no_gap", "no_pixels", "merged", "row"):
            with self.subTest(reason=reason):
                left, right = deepcopy(self.cells)
                image = self.image.copy()
                tokens = deepcopy(self.tokens)
                proof = right["second_pass"]["lines"][0]
                if reason == "weak":
                    proof["confidence"] = .45
                elif reason == "wrong_line":
                    proof["bbox"] = [91, 46, 139, 54]
                elif reason == "changed":
                    left["text"] += "!"
                elif reason == "conflict":
                    tokens[0]["bbox"] = [92, 22, 136, 32]
                elif reason == "merged":
                    left["column_nums"] = [0, 1]
                    right["column_nums"] = [2]
                elif reason == "row":
                    right["row_nums"] = [1]
                elif reason == "no_gap":
                    ImageDraw.Draw(image).rectangle((65, 23, 94, 29), fill=0)
                else:
                    image = Image.new("L", image.size, 255)
                table = {"cells": [left, right]}
                self.assertEqual(refine_layout(table, tokens, image)["cells"], [left, right])

    def test_two_different_lines_in_same_pair_are_moved_together(self):
        tokens = [line("Red box 10 (20)", [20, 2, 139, 14]), line("New box 11 (30)", [20, 21, 139, 33])]
        cells = [cell(0, "Red box 10 (20) New box 11 (30)", [0, 1]),
                 cell(1, "", [], [line("10 (20)", [92, 4, 138, 12]), line("11 (30)", [92, 23, 138, 31])])]
        result = refine_layout({"cells": cells}, tokens, picture(2, 21))
        self.assertEqual([c["text"] for c in result["cells"]], ["Red box New box", "10 (20) 11 (30)"])
        self.assertEqual(result["split_token_indices"], [0, 1])

    def test_one_previously_split_line_does_not_block_the_next(self):
        self.tokens[0] = line("Main Intro", [20, 2, 139, 14])
        left, right = self.cells
        left.update(text="Main Mode two Set B (8) More", token_indices=[0, 1, 3])
        left["token_fragments"] = [dict(source_index=0, text="Main", bbox=[20, 2, 68, 14])]
        right["token_fragments"] = [dict(source_index=0, text="Intro", bbox=[92, 2, 139, 14])]
        result = refine_layout({"cells": self.cells, "split_token_indices": [0]}, self.tokens, self.image)
        self.assertEqual([c["text"] for c in result["cells"]], ["Main Mode two More", "Intro Set B (8) Later"])
        self.assertEqual(result["split_token_indices"], [0, 1])
        self.assertEqual(result["layout_refinement"]["split_tokens"], [1])

    def test_two_dense_paragraphs_without_crop_reads_need_repeated_line_alignment(self):
        tokens = [line("First", [21, 2, 64, 14]), line("Other", [91, 2, 139, 14]),
                  line("Group A Group B", [20, 21, 139, 33]),
                  line("Last", [21, 39, 66, 51]), line("End", [91, 39, 136, 51])]
        cells = [cell(0, "First Group A Group B Last", [0, 2, 3]), cell(1, "Other\nEnd", [1, 4])]
        result = refine_layout({"cells": cells}, tokens, self.image)
        self.assertEqual([c["text"] for c in result["cells"]], ["First Group A Last", "Other Group B End"])
        tokens[4]["bbox"][0] = 113
        self.assertEqual(refine_layout({"cells": cells}, tokens, self.image)["cells"], cells)

    def test_adding_a_word_break_never_splits_digits_within_the_kept_value(self):
        tokens = [line("Amount 12345", [20, 21, 139, 33])]
        cells = [cell(0, "Amount", [], [line("Amount", [22, 23, 68, 31])]),
                 cell(1, "Amount 12345", [0], [line("12 345", [92, 23, 138, 31])])]
        result = refine_layout({"cells": cells}, tokens, self.image)
        self.assertEqual([c["text"] for c in result["cells"]], ["Amount", "12345"])

    def test_two_exact_reads_separate_touching_numbers_in_either_direction(self):
        tokens = [line("17.2099.18", [20, 21, 139, 33])]
        for source in (0, 1):
            with self.subTest(source=source):
                cells = [cell(0, "17.20", [], [line("17.20", [22, 23, 68, 31])]),
                         cell(1, "99.18", [], [line("99.18", [92, 23, 138, 31])])]
                cells[source].update(text="17.2099.18", token_indices=[0])
                result = refine_layout({"cells": cells}, tokens, self.image)
                self.assertEqual([c["text"] for c in result["cells"]], ["17.20", "99.18"])
                cells[1-source]["second_pass"]["lines"][0]["text"] = "99.19"
                self.assertEqual(refine_layout({"cells": cells}, tokens, self.image)["cells"], cells)

    def test_never_guess_a_cut_in_a_long_number_with_only_one_local_read(self):
        tokens = [line("1188556622", [20, 21, 139, 33])]
        cells = [cell(0, "1188556622", [0]), cell(1, "56622", [], [line("56622", [92, 23, 138, 31])])]
        self.assertEqual(refine_layout({"cells": cells}, tokens, self.image)["cells"], cells)

    def test_one_digit_can_have_more_ocr_padding_than_ink(self):
        image = Image.new("L", (105, 34), 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((55, 23, 76, 30), fill=0)
        draw.rectangle((84, 23, 88, 30), fill=0)
        tokens = [line("16.007", [53, 21, 95, 33])]
        cells = [cell(0, "16.007", [0], [line("16.00", [55, 23, 77, 31])]),
                 cell(1, "7", [], [line("7", [84, 23, 89, 31])])]
        result = refine_layout({"cells": cells}, tokens, image)
        self.assertEqual([c["text"] for c in result["cells"]], ["16.00", "7"])

    def test_neighbour_crop_with_stray_prefix_needs_column_evidence(self):
        tokens = [line("0.014 0.67", [20, 21, 139, 33])]
        cells = [cell(0, "0.014 0.67", [0], [line("0.014", [22, 23, 68, 31])]),
                 cell(1, "1.0.67", [], [line("1.0.67", [92, 23, 138, 31])])]
        cells[1]["second_pass"]["reason"] = "fill"
        self.assertEqual(refine_layout({"cells": cells}, tokens, self.image)["cells"], cells)
        for i, text in enumerate(("3.48", "6.00"), 1):
            cells.append(dict(cell(1, text, []), row_nums=[i]))
        result = refine_layout({"cells": cells}, tokens, self.image)
        self.assertEqual([c["text"] for c in result["cells"]][:2], ["0.014", "0.67"])
        cells[1]["text"] = "10.67"
        self.assertEqual(refine_layout({"cells": cells}, tokens, self.image)["cells"], cells)

    def test_final_png_draws_fragments_not_the_wide_box(self):
        cells = deepcopy(self.cells)
        for entry, box in zip(cells, [[20, 21, 68, 33], [92, 21, 139, 33]]):
            entry["token_fragments"] = [dict(source_index=1, bbox=box)]
        with TemporaryDirectory() as temp:
            a, b = (Path(temp) / name for name in ("single.png", "benchmark.png"))
            draw_overlay(self.image.convert("RGB"), {"cells": cells}, self.tokens, a)
            draw_cells(self.image, cells, self.tokens, b)
            for path in (a, b):
                with Image.open(path) as result:
                    self.assertEqual(result.getpixel((74, 21)), (255, 255, 255))
                    for xy in ((68, 25), (92, 25), (90, 3)):
                        self.assertEqual(result.getpixel(xy), (22, 160, 112))
