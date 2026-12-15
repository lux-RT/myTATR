"""Row/column evidence from the original prediction, independent of visit order."""
from collections import Counter, defaultdict
import re


def number_format(text):
    """Only unambiguous, standalone numbers vote on decimal precision."""
    match = re.fullmatch(r"[+\-−]?\d+(?:([.,])(\d+))?(%?)", text.strip())
    if not match:
        return None
    return match[1], len(match[2] or ""), match[3]


def pattern(text):
    return re.sub(r"\d+", "#", text.strip())


class TableContext:
    def __init__(self, cells):
        self.lines = defaultdict(list)
        for i, cell in enumerate(cells):
            for axis in ("row_nums", "column_nums"):
                keys = cell[axis]
                if len(keys) == 1 and cell["text"]:
                    self.lines[axis, keys[0]].append((i, cell["text"]))
        self.cells = cells

    def peers(self, index):
        cell = self.cells[index]
        for axis in ("column_nums", "row_nums"):
            if len(cell[axis]) == 1:
                yield [text for i, text in self.lines[axis, cell[axis][0]] if i != index]

    def number_vote(self, index, candidate):
        """Strong support in one direction, with no contrary majority."""
        target = number_format(candidate)
        if target is None:
            return False
        supported = False
        for peers in self.peers(index):
            counts = Counter(fmt for t in peers if (fmt := number_format(t)) is not None)
            total = sum(counts.values())
            if total >= 2 and max(counts.values()) >= .66 * total:
                if counts[target] < .66 * total:
                    return False
                supported = True
        return supported

    def repeated(self, index, candidate):
        old = self.cells[index]["text"]
        return any(values.count(candidate) >= 2 and old not in values
                   for values in self.peers(index))

    def format_vote(self, index, candidate):
        old = pattern(self.cells[index]["text"])
        target = pattern(candidate)
        for peers in self.peers(index):
            counts = Counter(map(pattern, peers))
            if counts[target] >= 2 and counts[target] > 2 * counts[old]:
                return True
        return False
