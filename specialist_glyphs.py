"""Pixel features shared by the training crop extractor and image-only recognizer."""
from math import ceil, floor

import numpy as np

DASH = "-–—−"
CLASSES = DASH+"+±×÷.,:;·•*†‡%°/()[]<>≤≥=0123456789IliaoOeBSxfcTsntμp"
WIDTH, HEIGHT = 12, 16
DIMS = WIDTH*HEIGHT+14


def body_size(gray):
    """Measure a typical glyph body from the picture alone, in pixels."""
    import cv2

    n, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray < 160), connectivity=8)
    width, height, area = stats[1:, 2:5].T
    valid = (height >= 5) & (height <= 40) & (width >= 2) & (width <= height*1.7) & (area >= 6)
    sizes = height[valid]
    return float(np.percentile(sizes, 65)) if len(sizes) >= 8 else 8.


def separate(gray, bbox, text, em):
    """Refuse touching and ambiguous alignments. Return one band per visible character."""
    x, y, r, b = bbox
    chip = gray[max(0, floor(y)):ceil(b), max(0, floor(x)):ceil(r)]
    h, w = chip.shape
    if not text or not w or not h or h > 3.5*em or len(text) > 36 or w > 3*em*len(text):
        return []
    ink = chip < 163
    if h >= 6 and w >= 12:
        rim = max(1, round(.15*h))
        for edge in (ink[:rim], ink[-rim:]):
            edge[edge.mean(axis=1) >= .9] = False
    cols = np.where(ink.any(axis=0))[0]
    if not len(cols):
        return []
    breaks = np.nonzero(cols[1:] > cols[:-1]+1)[0]+1
    if len(breaks)+1 != len(text):
        return []
    top, bottom = np.where(ink.any(axis=1))[0][[0, -1]]
    boxes = []
    l = int(cols[0])
    for boundary in [*breaks, len(cols)]:
        u = int(cols[boundary-1])+1
        rows = np.where(ink[:, l:u].any(axis=1))[0]
        a, d = int(rows[0]), int(rows[-1])+1
        if u-l > 2.6*em or d-a > 2.2*em:
            return []
        boxes.append((chip[a:d, l:u], a-int(top), int(bottom)+1-d))
        if boundary < len(cols):
            l = int(cols[boundary])
    return boxes


def features(piece, em, text, j):
    """Store appearance and context. The identity of the target is never a feature."""
    import cv2

    patch, above, below = piece
    h, w = patch.shape
    area = (255.-patch.astype(np.float32))/255.
    ink_w = float(area.sum(axis=1).max())
    ink_h = float(area.sum(axis=0).max())
    resized = cv2.resize(255-patch, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    data = np.empty(DIMS, dtype=np.uint8)
    data[:WIDTH*HEIGHT] = resized.ravel()
    left, right = text[:j], text[j+1:]
    data[-14:] = np.clip([w/em*116, h/em*116, ink_w/em*120, ink_h/em*120,
                          above/em*110, below/em*110, em*12, 85*w/h, 255*float(area.mean()),
                          255*(not left), 255*(not right), 255*left[-1:].isdigit(),
                          255*right[:1].isdigit(), 255*any(ch.isalpha() for ch in left+right)], 0, 255)
    return data


class Reader:
    """Run the trained classifier with NumPy in the OCR environment."""
    def __init__(self, model):
        with np.load(model, allow_pickle=False) as a:
            if str(a["alphabet"]) != CLASSES or a["w0"].shape[0] != DIMS:
                raise ValueError("Incompatible glyph classifier")
            self.layers = [(a[f"w{i}"], a[f"b{i}"]) for i in range(3)]

    def predict(self, patches):
        if not len(patches):
            return []
        x = np.asarray(patches, dtype=np.float32)/255.
        for i, (w, b) in enumerate(self.layers):
            x = x@w+b
            if i < 2:
                np.maximum(x, 0, out=x)
        probs = np.exp(x-x.max(axis=1, keepdims=True))
        return probs/probs.sum(axis=1, keepdims=True)
