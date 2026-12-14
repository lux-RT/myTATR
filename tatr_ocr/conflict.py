"""Recover disjoint grid slots from TATR's post-suppression merge indices."""
from collections import Counter
from itertools import product


def slot_counts(cells):
    return Counter(slot for cell in cells for slot in product(cell["row_nums"], cell["column_nums"]))


def resolve_cell_conflicts(structure, cells):
    """Rebuild only invalid grids. Upstream can shrink indices but retain a stale box."""
    rows, cols = structure["rows"], structure["columns"]
    counts = slot_counts(cells)
    if len(counts) == len(rows) * len(cols) and max(counts.values()) == 1:
        return cells

    occupied = set()
    result = []

    def add(rs, cs, subheader=False):
        slots = set(product(rs, cs))
        if occupied.intersection(slots):
            return
        occupied.update(slots)
        result.append({
            "row_nums": rs, "column_nums": cs,
            "header": all(rows[r].get("header", False) for r in rs),
            "subheader": subheader,
            "bbox": [cols[cs[0]]["bbox"][0], rows[rs[0]]["bbox"][1],
                     cols[cs[-1]]["bbox"][2], rows[rs[-1]]["bbox"][3]],
        })

    # Confidence decides any remaining conflict. Never keep an L-shaped merge.
    for span in sorted(structure["supercells"], key=lambda s: -s["score"]):
        rs = sorted(span.get("row_numbers", []))
        cs = sorted(span.get("column_numbers", []))
        if (rs and cs and rs == list(range(rs[0], rs[-1] + 1))
                and cs == list(range(cs[0], cs[-1] + 1))):
            add(rs, cs, span.get("subheader", False))
    for c, r in product(range(len(cols)), range(len(rows))):
        if (r, c) not in occupied:
            add([r], [c])
    return result
