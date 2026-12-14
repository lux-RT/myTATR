"""Reassemble OCR lines using layout evidence only. Do not normalize characters."""


def ordered_lines(tokens):
    """Share line detection with the frozen baseline, including its sort order."""
    lines = []
    for token in sorted(tokens, key=lambda t: (t["bbox"][1], t["bbox"][0])):
        x, y, xx, yy = token["bbox"]
        cy, height = (y + yy) / 2, yy - y
        line = next((line for line in lines if abs(line[0] - cy) <= .5 * min(line[1], height)), None)
        if line is None:
            line = [cy, height, []]
            lines.append(line)
        line[2].append(token)
    for _, _, words in sorted(lines, key=lambda line: line[0]):
        yield sorted(words, key=lambda t: t["bbox"][0])


def _separator(left, right):
    a, b = left["bbox"], right["bbox"]
    close = b[0] - a[2] <= .25 * min(a[3] - a[1], b[3] - b[1])
    if close and (right["text"].startswith(tuple(",.:;!?%)]}")) or
                  left["text"].endswith(tuple("([{"))):
        return ""
    return " "


def cell_text(tokens, reflow=False):
    lines = list(ordered_lines(tokens))
    if not reflow:
        return "\n".join(" ".join(t["text"] for t in line) for line in lines)
    parts = []
    previous = None
    for line in lines:
        top = min(t["bbox"][1] for t in line)
        bottom = max(t["bbox"][3] for t in line)
        if previous:
            prev_top, prev_bottom = previous
            gap = top - prev_bottom
            # Ordinary wrapping is one space. Retain paragraph-sized gaps.
            parts.append("\n" if gap > max(bottom - top, prev_bottom - prev_top) else " ")
        parts.append(line[0]["text"].strip())
        for left, right in zip(line, line[1:]):
            parts.extend((_separator(left, right), right["text"].strip()))
        previous = top, bottom
    return "".join(parts)
