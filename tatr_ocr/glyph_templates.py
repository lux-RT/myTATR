"""Per-image glyph evidence. No stored fonts, labels, or cross-paper state."""
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, floor

import numpy as np
from PIL import Image

from .cell_crop import _runs


@dataclass
class Glyph:
    center: float
    width: int
    height: int
    top: float
    bottom: float
    norm: np.ndarray

    @property
    def dash(self):
        return (self.width >= 3 and self.width >= self.height * 2 and
                .20 <= (self.top + self.bottom) / 2 <= .77 and self.bottom-self.top <= .38)

    @property
    def foot(self):
        return self.top >= .55 and self.bottom >= .78 and self.bottom-self.top <= .45

    def matches(self, mark):
        if mark in "-−–—":
            return self.dash
        if mark in ".,":
            return self.foot
        if mark in "*†‡′’'":
            return self.bottom < .79
        return self.bottom - self.top >= .40


def components(gray, bbox):
    """Tight vertical ink bands including detached dots over letters.

    Require evidence of a white gap between glyphs. For touching letters the
    caller must abstain from template comparison rather than guess a split.
    """
    x, y, r, b = bbox
    chip = gray[max(0, floor(y)):ceil(b), max(0, floor(x)):ceil(r)]
    if chip.size < 3:
        return []
    mask = chip < 176
    h, w = mask.shape
    rim = max(1, round(.13*h))
    if h > 5:
        for edge in (mask[:rim], mask[-rim:]):
            edge[edge.mean(axis=1) > .88] = False
    if w > 9:
        for col in (0, w-1):
            if mask[:, col].mean() > .94:
                mask[:, col] = False
    ys = np.flatnonzero(mask.any(axis=1))
    if not len(ys):
        return []
    start = int(ys[0])
    height = int(ys[-1])+1-start
    glyphs = []
    runs = _runs(mask.any(axis=0))
    if len(runs) > 48:
        return []
    for l, u in runs:
        ix = np.flatnonzero(mask[:, l:u].any(axis=1))
        a, d = int(ix[0]), int(ix[-1])+1
        crop = chip[a:d, l:u]
        bitmap = Image.fromarray(crop).resize((12, 16), Image.Resampling.BILINEAR)
        vector = np.maximum(0., 228. - np.asarray(bitmap, dtype=np.float32)).ravel()
        vector /= max(1., float(np.linalg.norm(vector)))
        glyphs.append(Glyph((l+u)/(2*w), u-l, d-a, (a-start)/height, (d-start)/height, vector))
    return glyphs


def similarity(a, b):
    # Trimmed coverage alone cannot distinguish a period from a superscript.
    penalty = (.16*abs(a.width-b.width)/max(a.width, b.width)
               + .12*abs(a.height-b.height)/max(a.height, b.height)
               + .18*abs(a.top-b.top) + .18*abs(a.bottom-b.bottom))
    return float(a.norm @ b.norm) - penalty


class Templates:
    """Build a capped sample of high-confidence reference glyphs in this table."""
    def __init__(self):
        self.bank = defaultdict(list)

    def remember(self, source, token, line, glyphs):
        if token["confidence"] < .95:
            return
        peaks = [(s, x, p) for s, x, p in line["peaks"] if s.strip()]
        text = "".join(token["text"].split())
        if len(peaks) != len(glyphs) or "".join(s for s, _, _ in peaks) != text:
            return
        if any(abs(spot - char.center) > .22 for (_, spot, _), char in zip(peaks, glyphs)):
            return
        added = set()
        for (mark, _, score), glyph in zip(peaks, glyphs):
            if (score >= .987 and glyph.matches(mark) and mark not in added
                    and len(self.bank[mark]) < 36):
                self.bank[mark].append((source, glyph))
                added.add(mark)

    def support(self, source, glyph, mark):
        # The two strongest exemplars must come from two *other* lines.
        values = sorted((similarity(glyph, y) for j, y in self.bank.get(mark, ()) if j != source),
                        reverse=True)
        return max(0., values[1]) if len(values) >= 2 else 0.

    def count(self):
        return sum(map(len, self.bank.values()))
