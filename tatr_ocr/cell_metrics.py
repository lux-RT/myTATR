"""Strict micro-averaged matches of nonempty logical cells."""
from collections import Counter

COUNT_FIELDS = ("matched_cells", "reference_cells", "predicted_cells")
CELL_FIELDS = ("cell_match", *COUNT_FIELDS, "cell_precision", "cell_f1")


def nonempty(cells):
    """Keep text verbatim, including spaces and line breaks. Count each span once."""
    keys = Counter()
    for cell in cells:
        text = cell["cell_text"] if "cell_text" in cell else cell["text"]
        if not isinstance(text, str):
            raise ValueError("Cell text must be a string")
        if text:
            keys[tuple(sorted(cell["row_nums"])), tuple(sorted(cell["column_nums"])), text] += 1
    return keys


def rates(matched, reference, predicted):
    if not 0 <= matched <= min(reference, predicted):
        raise ValueError("Invalid nonempty cell counts")
    return {"matched_cells": matched, "reference_cells": reference, "predicted_cells": predicted,
            "cell_match": matched/reference if reference else None,
            "cell_precision": matched/predicted if predicted else None,
            "cell_f1": 2*matched/(reference+predicted) if reference+predicted else None}


def cell_scores(truth, predictions):
    expected, actual = nonempty(truth), nonempty(predictions)
    return rates((expected & actual).total(), expected.total(), actual.total())


def aggregate_cells(scores):
    return rates(*(sum(row[k] for row in scores) for k in COUNT_FIELDS))


def percent(ratio):
    return "—" if ratio is None else f"{ratio:.2%}"
