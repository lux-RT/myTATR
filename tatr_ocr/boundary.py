"""Align occupied cells with OCR ink after assignment, without moving any text."""


def refine_cell_boundaries(cells, spans_by_cell):
    """Use outer row/column edges of spans, as in the TATR word-box adjustment.

    An OCR line can extend into an adjacent cell. Intersect it with the original
    grid before collecting extrema, so it cannot stretch a cell into its neighbor.
    Empty cells and invalid corrections keep their input rectangles.
    """
    edges = [{}, {}, {}, {}]

    def endpoints(cell):
        rows, cols = cell["row_nums"], cell["column_nums"]
        return cols[0], rows[0], cols[-1], rows[-1]

    for cell, spans in zip(cells, spans_by_cell, strict=True):
        left, top, right, bottom = cell["bbox"]
        for token in spans:
            x, y, xx, yy = token["bbox"]
            box = max(left, x), max(top, y), min(right, xx), min(bottom, yy)
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            for axis, (index, value) in enumerate(zip(endpoints(cell), box)):
                combine = min if axis < 2 else max
                edges[axis][index] = combine(edges[axis].get(index, value), value)

    for cell, spans in zip(cells, spans_by_cell, strict=True):
        if not spans:
            continue
        # Never expand a box. Keep the original on an inconsistent row/column.
        box = [(max if i < 2 else min)(old, edges[i].get(key, old))
               for i, (key, old) in enumerate(zip(endpoints(cell), cell["bbox"]))]
        if box[0] < box[2] and box[1] < box[3]:
            cell["bbox"] = box
