"""Compile training exemplars from the training corpus only. Hold out entire papers."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import numpy as np

from run_benchmark import read_json, sha, write_json
from specialist_glyphs import CLASSES, DASH, DIMS, body_size, features, separate

FOCUS = set(DASH+"±*†‡μ.%,°/×+IliOaScfB≤≥()[]")


def init(path):
    global DB
    import cv2
    cv2.setNumThreads(1)
    DB = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)


def extract(name):
    import cv2

    image, labels = DB.execute("SELECT image,words FROM samples WHERE id=?", (name,)).fetchone()
    gray = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE)
    em = body_size(gray)
    samples = []
    counts = Counter()
    # One in ten training papers is used for the character-level quality check.
    holdout = int(sha256(name.split("_table_")[0].encode()).hexdigest()[:8], 16) % 10 == 0
    for w in json.loads(labels):
        text = "".join(w["text"].split())
        if len(text) > 24 or not text:
            continue
        keep = []
        for j, c in enumerate(text):
            if c not in CLASSES:
                continue
            cap = 8 if c in DASH else 4 if c in FOCUS else 2
            if counts[c] < cap and (len(text) < 12 or c in FOCUS):
                keep.append(j)
        if not keep:
            continue
        boxes = separate(gray, w["bbox"], text, em)
        if not boxes:
            continue
        for j in keep:
            c = text[j]
            patch = boxes[j][0]
            h, width = patch.shape
            if c in DASH and (width < 2 or width < 1.25*h or h > max(3, em*.42)):
                continue
            if c in ".," and (h > .68*em or width > .75*em):
                continue
            if c.isalnum() and (h < .32*em or width > 1.95*em):
                continue
            x = features(boxes[j], em, text, j)
            samples.append(bytes([CLASSES.index(c), int(holdout)])+x.tobytes())
            counts[c] += 1
    return b"".join(samples)


def run(corpus, out, workers):
    info = read_json(corpus/"corpus.json")
    path = corpus/"training.db"
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as db:
        names = [k for k, in db.execute("SELECT id FROM samples ORDER BY rowid")]
    if (info["split"] != "train" or len(names) != info["count"] or
            sha256("\n".join(sorted(names)).encode()).hexdigest() != info["ids_sha256"]):
        raise ValueError("Wrong training subset")
    out.mkdir(exist_ok=True, parents=True)
    dest = out/"glyphs.bin"
    with dest.open("wb") as f, ProcessPoolExecutor(workers, initializer=init, initargs=(path,)) as pool:
        for i, data in enumerate(pool.map(extract, names, chunksize=8), 1):
            f.write(data)
            if i % 500 == 0:
                print(i, "/", len(names), "tables,", f.tell()//(DIMS+2), "characters", flush=True)
    write_json(out/"examples.json", dict(corpus=info, alphabet=CLASSES, size=DIMS,
               sha256=sha(dest), sources={p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("specialist_glyphs.py"))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
