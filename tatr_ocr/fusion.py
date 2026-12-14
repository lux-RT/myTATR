"""Adapt Transformers objects and OCR tokens to Microsoft's cell postprocessor."""
from copy import deepcopy
import math

from third_party.tatr import postprocess as pp
from .assignment import DEFAULT_WEIGHTS, assign_tokens_to_cells, overlaps
from .boundary import refine_cell_boundaries
from .conflict import resolve_cell_conflicts
from .text_processing import cell_text

LABELS = ("table", "table column", "table row", "table column header",
          "table projected row header", "table spanning cell")
FEATURES = ("boundary", "text", "assignment", "conflict")


def _valid_box(box):
    return (len(box) == 4 and all(math.isfinite(x) for x in box)
            and box[2] > box[0] and box[3] > box[1])


def fuse(objects, tokens, threshold=0.5, *, features=(), image=None, weights=DEFAULT_WEIGHTS):
    """Reconstruct one cropped table; never use ground-truth annotations.

    Build structure without OCR first: missing OCR must not prune blank rows.
    Without feature flags use the existing >=50% coverage rule. Optional
    cross-column splitting requires the original image in token coordinates.
    """
    features = set(features)
    if not features.issubset(FEATURES):
        raise ValueError(f"Unknown postprocessing options: {features.difference(FEATURES)}")
    if (len(weights) != 4 or any(w < 0 for w in weights) or not math.isclose(sum(weights), 1.)):
        raise ValueError("Expected four nonnegative assignment weights summing to one")
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    filtered = [deepcopy(o) for o in objects if o["label"] in LABELS
                and o["score"] >= threshold and _valid_box(o["bbox"])]
    tables = [o for o in filtered if o["label"] == "table"]
    if not tables:
        raise ValueError("No valid table detected; use a cropped table image or lower the threshold.")
    if len(tables) != 1:
        raise ValueError("Multiple tables detected; supply one cropped table image at a time.")
    table = tables[0]
    table["page_num"] = 0
    inside = [o for o in filtered if pp.iob(o["bbox"], table["bbox"]) >= .5]
    for o in inside:
        o["label"] = LABELS.index(o["label"])
    thresholds = {label: threshold for label in LABELS}
    structure, raw_cells, _ = pp.objects_to_cells(table, inside, [], LABELS, thresholds)
    if not raw_cells:
        raise ValueError("Detected table has no usable rows or columns.")
    for token in tokens:
        if not _valid_box(token["bbox"]):
            raise ValueError("OCR token has an invalid bbox")
    if "conflict" in features:
        raw_cells = resolve_cell_conflicts(structure, raw_cells)
    candidates = [overlaps(token, raw_cells) for token in tokens]
    ambiguous = [i for i, choices in enumerate(candidates) if sum(v >= .2 for _, v in choices) > 1]
    if "assignment" in features:
        groups, scores = assign_tokens_to_cells(raw_cells, tokens, candidates, image, weights)
    else:
        # Same first-maximum tie break and >= 0.5 threshold as slot_into_containers.
        # Use the overlaps already collected for diagnostics rather than a second
        # Cartesian pass through every OCR box and every cell.
        groups = [[] for _ in raw_cells]
        scores = []
        for i, choices in enumerate(candidates):
            best, score = max(choices, key=lambda item: item[1], default=(None, 0.))
            scores.append(score)
            if score >= .5:
                groups[best].append((i, tokens[i]))
    assigned = set()
    split = set()
    cells = []
    spans_by_cell = []
    for raw, group in zip(raw_cells, groups, strict=True):
        indices = [i for i, _ in group]
        assigned.update(indices)
        spans = [token for _, token in group]
        spans_by_cell.append(spans)
        cells.append({"bbox": raw["bbox"], "row_nums": sorted(raw["row_nums"]),
                      "column_nums": sorted(raw["column_nums"]), "text": cell_text(spans, "text" in features),
                      "column header": raw["header"], "projected row header": raw["subheader"],
                      "token_indices": indices,
                      "ocr_confidence": sum(t["confidence"] for t in spans) / len(spans) if spans else None})
        for i, part in group:
            if part is not tokens[i]:
                split.add(i)
                cells[-1].setdefault("token_fragments", []).append(
                    {"source_index": i, "text": part["text"], "bbox": part["bbox"]})
    if "boundary" in features:
        refine_cell_boundaries(cells, spans_by_cell)
    cells.sort(key=lambda c: (min(c["row_nums"]), min(c["column_nums"])))
    return {"rows": len(structure["rows"]), "columns": len(structure["columns"]),
            "bbox": table["bbox"], "cells": cells,
            **({"postprocess": sorted(features), "split_token_indices": sorted(split)} if features else {}),
            "assigned_tokens": len(assigned),
            "unassigned_tokens": [t for i, t in enumerate(tokens) if i not in assigned],
            "ambiguous_token_indices": ambiguous,
            "mean_token_cell_overlap": sum(scores) / len(scores) if scores else None}
