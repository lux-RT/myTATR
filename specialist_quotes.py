"""Infer apostrophe shape from local ink. Only the fit command reads training words."""
import argparse
from hashlib import sha256
import json
from math import floor, ceil
from pathlib import Path
import sqlite3

import numpy as np

from run_benchmark import read_json, sha, write_json

QUOTES = "'’′"


def width(c):
    if c in "il1fjt.,:; !()"+QUOTES:
        return .32
    return .85 if c.isupper() or c in "mw" else .58


def sample(gray, bbox, text, offset, anchor=None):
    """Anchor from model time steps, or proportional advance in a training word."""
    import cv2
    x, y, r, b = bbox
    l, top = max(0, floor(x)), max(0, floor(y))
    patch = gray[top:ceil(b), l:ceil(r)]
    if min(patch.shape, default=0) < 3 or len(text) < 2:
        return
    if anchor is None:
        units = [width(c) for c in text]
        anchor = (sum(units[:offset])+.5*units[offset])/sum(units)
    target = (x-l)+(r-x)*anchor
    h, w = patch.shape
    ink = np.uint8(patch < 185)
    ink[ink.sum(1) > .95*w] = 0
    _, _, parts, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    tall = [(j, j+d) for _, j, _, d, _ in parts[1:] if d >= .36*h]
    if not tall:
        return
    baseline = float(np.percentile([j for i, j in tall], 60))
    size = max(3., baseline-min(i for i, j in tall))
    candidates = []
    for i, j, u, d, area in parts[1:].tolist():
        distance = abs(i+.5*u-target)/size
        if (distance > .64 or d > .59*size or u > .54*size or d < .10*size or
                j+d/2 > baseline-.52*size or area < 2):
            continue
        candidates.append((distance, i, j, u, d))
    if not candidates:
        return
    _, i, j, u, d = min(candidates)
    tile = np.pad(255-patch, 1)[j:j+d+2, i:i+u+2]
    glyph = cv2.resize(tile, (7, 9), interpolation=cv2.INTER_LINEAR).astype(np.float32)/255
    left, right = text[:offset], text[offset+1:]
    return np.array([*glyph.ravel(), u/size, d/size, u/d, d/8, size/16.,
                     (baseline-j)/size, left[-1:].isalpha(), right[:1].isalpha(),
                     left[-1:].isnumeric(), right[:1].isnumeric()], dtype=np.float32)


def extract(corpus, out):
    import cv2
    info = read_json(corpus/"corpus.json")
    if info["split"] != "train":
        raise ValueError("Training images required")
    x, y, test = [], [], []
    with sqlite3.connect((corpus/"training.db").resolve().as_uri()+"?mode=ro", uri=True) as db:
        names = [k for k, in db.execute("SELECT id FROM samples ORDER BY id")]
        if sha256("\n".join(names).encode()).hexdigest() != info["ids_sha256"]:
            raise ValueError("Invalid training set")
        for name in names:
            words = json.loads(db.execute("SELECT words FROM samples WHERE id=?", (name,)).fetchone()[0])
            cases = [(w, i) for w in words for i, c in enumerate(w["text"]) if c in QUOTES]
            if not cases:
                continue
            data = db.execute("SELECT image FROM samples WHERE id=?", (name,)).fetchone()[0]
            gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            is_test = int(sha256(name.split("_table_")[0].encode()).hexdigest()[:8], 16) % 10 == 0
            for w, i in cases:
                vec = sample(gray, w["bbox"], w["text"], i)
                if vec is not None:
                    x.append(vec)
                    y.append(QUOTES.index(w["text"][i]))
                    test.append(is_test)
    np.savez_compressed(out/"marks.npz", x=x, y=y, test=test, corpus=info["ids_sha256"], reader=sha(__file__))
    print("Marks extracted:", len(x), "held out:", sum(test))


def infer(model, x):
    a = x@model["w0"]+model["b0"]
    a = np.maximum(0., a)@model["w1"]+model["b1"]
    p = np.exp(a-a.max(axis=-1, keepdims=True))
    return p/p.sum(axis=-1, keepdims=True)


def fit(out):
    import torch
    from torch import nn
    seed = 20261219
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    with np.load(out/"marks.npz", allow_pickle=False) as a:
        raw, y, held = a["x"], a["y"].astype(np.int64), a["test"]
        corpus = str(a["corpus"])
        if str(a["reader"]) != sha(__file__):
            raise ValueError("Changed extractor")
    x, target = torch.tensor(raw[~held]), torch.tensor(y[~held])
    model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Dropout(.10), nn.Linear(32, len(QUOTES)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=.002)
    for epoch in range(45):
        for batch in torch.randperm(len(x)).split(128):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x[batch]), target[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    params = {k: v.detach().numpy() for k, v in
              zip(("w0", "b0", "w1", "b1"), (model[0].weight.T, model[0].bias, model[3].weight.T, model[3].bias))}
    prob = infer(params, raw[held])
    np.testing.assert_allclose(prob, model(torch.tensor(raw[held])).softmax(1).detach().numpy(), atol=1e-5)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (y[held], prob.argmax(axis=1)), 1)
    meta = dict(reader=sha(__file__), corpus=corpus, counts=cm.tolist(), train=len(x), labels=QUOTES,
                held=int(held.sum()), correct=int(cm.trace()), seed=seed)
    write_json(out/"quotes.json", dict(meta, **{k: v.tolist() for k, v in params.items()}))
    print(meta)


def load(path):
    obj = read_json(path)
    return {k: np.array(obj[k], dtype=np.float32) for k in ("w0", "b0", "w1", "b1")}


def review(text, proposal, box, peaks, gray, model):
    """Use pixel evidence for apostrophes, including cases where the prior is inconclusive."""
    out = list(proposal)
    for j, c in enumerate(text):
        if c != "'":
            continue
        out[j] = c
        anchor = None
        if "".join(p[0] for p in peaks) == text:
            anchor = peaks[j][1]
        vec = sample(gray, box, text, j, anchor)
        if vec is None:
            continue
        p = infer(model, vec)
        k = int(p.argmax())
        if k and p[k] >= (.78 if proposal[j] == QUOTES[k] else .93):
            out[j] = QUOTES[k]
    return "".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.corpus:
        extract(args.corpus, args.out)
    else:
        fit(args.out)
