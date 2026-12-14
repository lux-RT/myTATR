from collections import Counter
from copy import deepcopy
import unittest

from PIL import Image, ImageDraw

from tatr_ocr.fusion import fuse
from tatr_ocr.export import table_html, table_csv


def obj(label, bbox, score=.99):
    return dict(label="table" + (" " + label if label else ""), bbox=bbox, score=score)


def grid(columns=2):
    width = columns * 100
    return ([obj("", [0, 0, width, 60]), obj("row", [0, 0, width, 30]),
             obj("row", [0, 30, width, 60])] +
            [obj("column", [x, 0, x + 100, 60]) for x in range(0, width, 100)])


def word(text, box):
    return dict(text=text, bbox=box, confidence=.99)


def positions(cells):
    return Counter((r, c) for cell in cells for r in cell["row_nums"] for c in cell["column_nums"])


class Improvements(unittest.TestCase):
    def test_assignment_weights_only_affect_ambiguous_candidates(self):
        tokens = [word("A", [20, 24, 55, 37]), word("B", [110, 24, 155, 32]),
                  word("C", [110, 41, 155, 52])]
        result = fuse(grid(), tokens, features=["assignment"], weights=(1, 0, 0, 0))
        self.assertEqual([c["text"] for c in result["cells"]], ["", "B", "A", "C"])
        for weights in ((), (0, 0, 0, 0), (1, .1, -.1, 0), (.5, .2, .1, float("nan"))):
            with self.assertRaises(ValueError):
                fuse(grid(), tokens, features=["assignment"], weights=weights)

    def test_unmodified_policy_preserves_upstream_ties_half_overlap_and_sources(self):
        tokens = [word("X", [50, 5, 150, 24]), word("Y", [150, 33, 250, 52]),
                  word("Z", [151, 33, 251, 52])]
        baseline = fuse(grid(), tokens)
        self.assertEqual([c["token_indices"] for c in baseline["cells"]], [[0], [], [], [1]])
        self.assertEqual(baseline["unassigned_tokens"], tokens[2:])
        self.assertEqual(baseline["ambiguous_token_indices"], [0])
        self.assertAlmostEqual(baseline["mean_token_cell_overlap"], 1.49 / 3)

    def run_features(self, objects, tokens, *features, image=None):
        return fuse(objects, tokens, features=features, image=image)

    def test_bounds_follow_ink_in_populated_rows_and_columns_only(self):
        tokens = [word("A", [10, 4, 20, 17]), word("B", [110, 6, 150, 20]),
                  word("C", [5, 33, 45, 50])]
        old = fuse(grid(), tokens)
        result = self.run_features(grid(), tokens, "boundary")
        self.assertEqual([c["bbox"] for c in result["cells"]],
                         [[5, 4, 45, 20], [110, 4, 150, 20], [5, 33, 45, 50], [100, 30, 200, 60]])
        for field in ("text", "token_indices", "row_nums", "column_nums"):
            self.assertEqual([c[field] for c in old["cells"]], [c[field] for c in result["cells"]])

    def test_merged_header_only_controls_outer_edges(self):
        objects = grid() + [obj("column header", [0, 0, 200, 30]),
                            obj("spanning cell", [0, 0, 200, 30])]
        tokens = [word("Year", [60, 5, 145, 25]), word("First", [15, 35, 62, 50]),
                  word("Last", [120, 35, 175, 51])]
        cells = self.run_features(objects, tokens, "boundary")["cells"]
        self.assertEqual([c["bbox"] for c in cells],
                         [[15, 5, 175, 25], [15, 35, 62, 51], [120, 35, 175, 51]])

    def test_protruding_ocr_cannot_invert_or_cross_adjacent_cells(self):
        tokens = [word("1", [30, 5, 140, 22]), word("2", [65, 2, 190, 18])]
        left, right = self.run_features(grid(), tokens, "boundary")["cells"][:2]
        self.assertLessEqual(left["bbox"][2], right["bbox"][0])
        for c in (left, right):
            x, y, xx, yy = c["bbox"]
            self.assertTrue(x < xx and y < yy)

    def test_spans_use_updated_indices_after_confidence_suppression(self):
        objects = grid(3) + [obj("column header", [0, 0, 300, 60]),
                             obj("spanning cell", [0, 0, 300, 30], .8),
                             obj("spanning cell", [200, 0, 300, 60])]
        tokens = [word("Header", [40, 8, 140, 25]), word("P", [220, 7, 240, 22])]
        self.assertEqual(positions(fuse(objects, tokens)["cells"])[0, 2], 2)
        table = self.run_features(objects, tokens, "conflict")
        self.assertEqual(positions(table["cells"]), Counter((r, c) for r in range(2) for c in range(3)))
        self.assertEqual(table["cells"][0]["bbox"], [0, 0, 200, 30])
        self.assertEqual(table["cells"][1]["row_nums"], [0, 1])
        self.assertIn('colspan="2"', table_html(table))
        self.assertEqual(table_csv(table).splitlines(), ["Header,,P", ",,"])

    def test_empty_table_and_valid_merges_do_not_change(self):
        objects = grid() + [obj("spanning cell", [0, 0, 100, 60])]
        result = self.run_features(objects, [], "conflict", "boundary")
        self.assertEqual(result["cells"], fuse(objects, [])["cells"])

    def test_text_joins_wrapped_lines_but_not_separate_paragraphs(self):
        tokens = [word("alpha", [5, 12, 40, 20]), word("Group", [4, 2, 50, 10]),
                  word("one", [105, 2, 140, 9]), word("two", [105, 22, 135, 29])]
        original = deepcopy(tokens)
        improved = self.run_features(grid(), tokens, "text")
        self.assertEqual([c["text"] for c in improved["cells"]][:2], ["Group alpha", "one\ntwo"])
        self.assertEqual(tokens, original)
        self.assertEqual(fuse(grid(), tokens)["cells"][0]["text"], "Group\nalpha")

    def test_punctuation_uses_gap_and_never_fabricates_decimal_points(self):
        tokens = [word("22", [5, 2, 25, 14]), word("%", [25, 2, 30, 14]),
                  word("2", [120, 2, 129, 14]), word("2", [145, 2, 155, 14])]
        table = self.run_features(grid(), tokens, "text")
        self.assertEqual([c["text"] for c in table["cells"]][:2], ["22%", "2 2"])

    def test_peer_alignment_resolves_an_ambiguous_row_but_keeps_footnotes_out(self):
        # A straddles the row edge. Its baseline aligns with B, not with C.
        tokens = [word("A", [20, 24, 55, 37]), word("B", [110, 24, 155, 32]),
                  word("C", [110, 41, 155, 52]), word("footnote", [5, 57, 110, 73])]
        self.assertEqual(fuse(grid(), tokens)["cells"][2]["text"], "A")
        result = self.run_features(grid(), tokens, "assignment")
        self.assertEqual([c["text"] for c in result["cells"]], ["A", "B", "", "C"])
        self.assertEqual(result["unassigned_tokens"], tokens[-1:])
        self.assertEqual(result["assigned_tokens"], 3)

    def test_cross_column_split_needs_an_ink_gap_and_an_unambiguous_text_break(self):
        token = word("Gene name UCP1", [15, 5, 145, 23])
        original = deepcopy(token)
        image = Image.new("L", (200, 60), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle([16, 7, 92, 19], fill=0)
        draw.rectangle([109, 7, 144, 19], fill=0)
        table = self.run_features(grid(), [token], "assignment", image=image)
        self.assertEqual([c["text"] for c in table["cells"]][:2], ["Gene name", "UCP1"])
        self.assertEqual([c["token_indices"] for c in table["cells"]][:2], [[0], [0]])
        self.assertEqual(table["assigned_tokens"], 1)
        self.assertEqual(table["split_token_indices"], [0])
        self.assertEqual(token, original)
        for picture in (None, Image.new("L", image.size, 255), Image.new("L", image.size, 0)):
            kept = self.run_features(grid(), [token], "assignment", image=picture)
            self.assertEqual([c["text"] for c in kept["cells"] if c["text"]], ["Gene name UCP1"])
        number = word("121234567890", token["bbox"])
        kept = self.run_features(grid(), [number], "assignment", image=image)
        self.assertEqual(kept["split_token_indices"], [])

    def test_same_token_stays_whole_in_a_merged_cell(self):
        objects = grid() + [obj("spanning cell", [0, 0, 200, 30])]
        image = Image.new("L", (200, 60), "white")
        table = self.run_features(objects, [word("Left Right", [20, 5, 180, 23])],
                                  "assignment", "conflict", "boundary", "text", image=image)
        self.assertEqual(table["cells"][0]["text"], "Left Right")
        self.assertEqual(table["split_token_indices"], [])
        self.assertEqual(table["cells"][0]["column_nums"], [0, 1])

    def test_reject_unknown_switch(self):
        with self.assertRaises(ValueError):
            self.run_features(grid(), [], "random")
