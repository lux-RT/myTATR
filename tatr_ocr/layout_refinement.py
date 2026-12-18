"""Reconcile adjacent cells and restore visible word gaps without re-running OCR."""
from collections import Counter
from copy import deepcopy
import re

import numpy as np

from .cell_crop import crop_lines
from .column_split import advance as _advance, same_line, verified_pair
from .context_consistency import TableContext
from .text_processing import cell_text


def _gaps(gray, box, text):
    lines = crop_lines(gray, box)
    if len(lines) != 1:
        return {}
    x, y, right, bottom = lines[0][0]
    height, width = bottom-y, right-x
    if height < 5:
        return {}
    blank = gray[y:bottom, x:right].min(axis=0) > 184
    edges = np.flatnonzero(np.diff(np.r_[False, blank, False].astype(np.int8)))
    cuts = [(l, r) for l, r in zip(edges[::2], edges[1::2]) if l and r < width]
    # Assign a white band to a single boundary. This prevents counting the
    # gap before an operator a second time on its right.
    scale = width / _advance(text)
    positions = np.cumsum([_advance(c)*scale for c in text])
    gaps = {}
    for left, right in cuts:
        center = (left+right)/2
        index = int(np.argmin(abs(positions-center)))
        if abs(positions[index]-center) <= .45*height:
            gaps[index+1] = max(gaps.get(index+1, 0.), float(right-left)/height)
    return gaps


def _spaced(cells):
    """Record existing conventions without using this pass's own edits."""
    spaced = re.compile(r"(?<= )[±×=]|[±×=<>≤≥](?= )")
    return Counter(op for c in cells for op in set(spaced.findall(c["text"])))


def _insert_gaps(index, text, box, gray, context, style):
    if not re.search(r"[±=×<>≥≤(]", text):
        return text
    gaps = _gaps(gray, box, text)
    cuts = set()
    for m in re.finditer(r"[±=×]|(?<=\d)\((?=\d)|[<>≤≥](?=\d)", text):
        p, op = m.start(), m[0]
        left, right = gaps.get(p, 0.), gaps.get(p+1, 0.)
        if op in "±=×":
            a, b = text[:p].rstrip(), text[p+1:].lstrip()
            if not a or not b or not a[-1].isalnum() or not b[0].isalnum():
                continue
            left = max(left, gaps.get(len(a), 0.))
            right = max(right, gaps.get(len(text)-len(b), 0.))
            if min(left, right) < .2 or not (style[op] or op == "×"):
                continue
            if left+right >= .6 or (op == "±" and min(left, right) >= .22):
                if len(a) == p:
                    cuts.add(p)
                if len(b) == len(text)-p-1:
                    cuts.add(p+1)
        elif op == "(":
            proposed = text[:p] + " " + text[p:]
            if left >= .36 or (left >= .23 and context.format_vote(index, proposed)):
                cuts.add(p)
        else:
            # Compare paired labels with complementary signs (e.g. "<" and
            # "≥") without deriving the sign, operand or threshold from peers.
            paired = re.escape(text[:p]) + r"[<>≤≥] " + re.escape(text[p+1:])
            if ((right >= .4 and style[op]) or right >= .6
                    or (right >= .2 and any(re.fullmatch(paired, c["text"]) for c in context.cells))):
                cuts.add(p+1)
    return "".join((" " if j in cuts else "") + ch for j, ch in enumerate(text))


def _supported_number(target, part, context, other):
    if not part.isascii() or not part.isdigit() or not context.number_vote(other, part):
        return False
    read = target.get("second_pass", {}).get("local")
    if read == part:
        return True
    if not read or len(part) > 6 or len(target["row_nums"]) != 1:
        return False
    row = target["row_nums"][0]
    matches = set()
    for peer in context.cells:
        value = peer["text"]
        if (peer["column_nums"] == target["column_nums"] and len(peer["row_nums"]) == 1
                and value.isascii() and value.isdigit() and len(value) <= 6
                and int(value)-int(part) == peer["row_nums"][0]-row):
            matches.add(peer["row_nums"][0])
    return len(matches) >= 2


def _crossing(source, target, row, token, leftward, context, other):
    """A wide OCR box may duplicate a neighbour already read by local OCR."""
    x, y, right, bottom = token["bbox"]
    a, b, c, d = target["bbox"]
    if (not b <= (y+bottom)/2 <= d
            or min(right, c)-max(x, a) < max(2., .25*(bottom-y))):
        return
    local = source.get("second_pass", {})
    if local.get("local_confidence", 0) < .85:
        return
    for sep in re.finditer(r"\s+", token["text"]):
        first, last = token["text"][:sep.start()], token["text"][sep.end():]
        part, keep = (first, last) if leftward else (last, first)
        if not keep or not part:
            continue
        if part != target["text"]:
            # An empty slot must have independent support. Never infer a
            # missing number solely from a sequence of neighbouring values.
            if target["text"] or not _supported_number(target, part, context, other):
                continue
        rebuilt = cell_text([dict(t, text=keep) if t is token else t for t in row], True)
        if local["local"] != rebuilt:
            continue
        seam = (source["bbox"][0]+c if leftward else source["bbox"][2]+a)/2
        expected = x + (right-x)*_advance(first)/(_advance(first)+_advance(last))
        if not x < seam < right or abs(expected-seam) > max(bottom-y, .12*(right-x)):
            continue
        boxes = ([x, y, seam, bottom], [seam, y, right, bottom])
        yield rebuilt, part, keep, boxes if leftward else boxes[::-1]


def _splits(cells, tokens, context):
    neighbours = {}
    for i, c in enumerate(cells):
        rows = tuple(c["row_nums"])
        neighbours[rows, c["column_nums"][0], 1] = i
        neighbours[rows, c["column_nums"][-1], -1] = i
    for i, cell in enumerate(cells):
        if not cell.get("second_pass") or not cell["token_indices"] or cell.get("token_fragments"):
            continue
        row = [tokens[j] for j in cell["token_indices"]]
        if cell_text(row, True) != cell["text"]:
            continue
        for direction, col in ((-1, cell["column_nums"][0]-1), (1, cell["column_nums"][-1]+1)):
            j = neighbours.get((tuple(cell["row_nums"]), col, direction))
            if j is None or cells[j]["token_indices"]:
                continue
            for idx, token in zip(cell["token_indices"], row, strict=True):
                for proposal in _crossing(cell, cells[j], row, token, direction < 0, context, j):
                    yield i, j, idx, proposal


def _assigned_lines(cell, tokens):
    fragments = {p["source_index"]: p for p in cell.get("token_fragments", ())}
    return [fragments.get(k, tokens[k]) for k in cell["token_indices"]]


def _line_splits(cells, tokens, context, gray, reserved):
    """Resolve several different lines in one pair against the same frozen cells."""
    by_col, rows = {}, {}
    for i, cell in enumerate(cells):
        if i in reserved or len(cell["column_nums"]) != 1:
            continue
        if any("bbox" not in p or "text" not in p for p in cell.get("token_fragments", ())):
            continue
        row = _assigned_lines(cell, tokens)
        if row and cell_text(row, True) != cell["text"]:
            continue  # Preserve edits already made by earlier stages.
        rows[i] = row
        by_col[tuple(cell["row_nums"]), cell["column_nums"][0]] = i
    candidates = []
    for (span, col), left in by_col.items():
        right = by_col.get((span, col+1))
        if right is None:
            continue
        seam = (cells[left]["bbox"][2] + cells[right]["bbox"][0])/2
        for side, (src, dst) in enumerate(((left, right), (right, left))):
            for k, token in zip(cells[src]["token_indices"], rows[src]):
                if "source_index" in token:
                    continue
                box = token["bbox"]
                if not box[0] < seam < box[2] or any(same_line(box, t["bbox"]) for t in rows[dst]):
                    continue
                parts = verified_pair(cells[left], cells[right], token, side, gray, context, dst,
                                      (rows[left], rows[right]))
                if parts:
                    candidates.append((k, src, dst, parts[side], parts[1-side]))
    # Each input belongs to just one pair. Two wide boxes on the same line
    # cannot both lay claim to the same destination.
    counts = Counter(k for k, *_ in candidates)
    for k, src, dst, keep, part in candidates:
        if counts[k] != 1 or any(j != k and target == dst and same_line(part["bbox"], piece["bbox"])
                                 for j, _, target, _, piece in candidates):
            continue
        yield k, src, dst, keep, part


def refine_layout(table, tokens, image, *, split=True, spacing=True):
    """One simultaneous, content-preserving pass on a frozen prediction."""
    result = deepcopy(table)
    cells = table["cells"]
    context = TableContext(cells)
    changed, decisions = set(), Counter()

    def update(index, new, reason):
        c = result["cells"][index]
        if c["text"] != new:
            c["layout_review"] = {"before": c["text"], "reason": reason,
                                  "previous_confidence": c["ocr_confidence"]}
            c.update(text=new, ocr_confidence=None)
            decisions[reason] += 1
            changed.add(index)

    proposals = list(_splits(cells, tokens, context)) if split else []
    uses = Counter(i for src, dst, *_ in proposals for i in (src, dst))
    splits = []
    for src, dst, token_id, (text, part, keep, boxes) in proposals:
        if uses[src] != 1 or uses[dst] != 1:
            continue
        update(src, text, "split")
        update(dst, part, "recover")
        result["cells"][dst]["token_indices"].append(token_id)
        for index, value, box in zip((dst, src), (part, keep), boxes, strict=True):
            result["cells"][index].setdefault("token_fragments", []).append(
                {"source_index": token_id, "text": value, "bbox": box})
        splits.append(token_id)
    gray = np.asarray(image.convert("L")) if split or spacing else None
    if split:
        reasons = {}
        for k, src, dst, keep, part in _line_splits(cells, tokens, context, gray, uses):
            splits.append(k)
            reasons[src] = "split"
            reasons.setdefault(dst, "recover")
            result["cells"][dst]["token_indices"].append(k)
            for index, piece in ((src, keep), (dst, part)):
                result["cells"][index].setdefault("token_fragments", []).append(
                    {"source_index": k, **piece})
        for index, reason in reasons.items():
            row = _assigned_lines(result["cells"][index], tokens)
            update(index, cell_text(row, True), reason)
    if splits:
        result["split_token_indices"] = sorted(set(result.get("split_token_indices", [])) | set(splits))
    if spacing:
        style = _spaced(cells)
        for i, cell in enumerate(cells):
            if i in changed or cell.get("token_fragments"):
                continue
            text, indices = cell["text"], cell["token_indices"]
            if "\n" in text and cell.get("second_pass", {}).get("local") == text.replace("\n", " "):
                update(i, text.replace("\n", " "), "wrap")
            elif (len(indices) == 1 and text and
                  tokens[indices[0]]["text"].replace(" ", "") == text.replace(" ", "")):
                box = tokens[indices[0]]["bbox"]
                update(i, _insert_gaps(i, text, box, gray, context, style), "gap")
    result["layout_refinement"] = {"changed": len(changed), "decisions": dict(decisions),
                                   "split_tokens": splits}
    return result
