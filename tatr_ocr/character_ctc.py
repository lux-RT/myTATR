"""Small CTC prefix search on PP-OCRv6 probabilities, including blank paths."""
from collections import defaultdict
from math import isfinite

import numpy as np


def character_paths(steps, alphabet, limit=6):
    """Accumulate blank-ending and nonblank-ending path masses separately.

    Keep token IDs until the last step so repeated characters, spaces and
    multi-codepoint tokens obey the recognition head's CTC convention.
    """
    beam = {(): (1., 0.)}
    for step in steps:
        nxt = defaultdict(lambda: [0., 0.])
        for prefix, (blank, ink) in beam.items():
            for code, p in step:
                if not code:
                    nxt[prefix][0] += (blank + ink) * p
                elif prefix and code == prefix[-1]:
                    nxt[prefix][1] += ink * p
                    if blank:
                        nxt[prefix + (code,)][1] += blank * p
                else:
                    nxt[prefix + (code,)][1] += (blank + ink) * p
        ordered = sorted(nxt.items(), key=lambda item: -sum(item[1]))[:limit]
        mass = sum(sum(v) for _, v in ordered)
        if not isfinite(mass) or mass <= 0:
            raise ValueError("No valid CTC path")
        beam = {k: (a/mass, b/mass) for k, (a, b) in ordered}
    texts = defaultdict(float)
    for ids, weights in beam.items():
        texts["".join(alphabet[j] for j in ids).strip()] += sum(weights)
    # These are relative masses within the retained beam, not calibrated scores.
    return [[text, round(weight, 7)] for text, weight in
            sorted(texts.items(), key=lambda item: -item[1]) if weight > 1e-6]


def decode(probabilities, alphabet):
    """Keep the top three symbols at ambiguous frames, even when blank wins."""
    if probabilities.ndim != 2 or probabilities.shape[1] != len(alphabet) or not len(probabilities):
        raise ValueError("Incompatible OCR vocabulary or shape")
    best = probabilities.argmax(axis=1)
    scores = probabilities[np.arange(len(best)), best]
    if not np.isfinite(scores).all() or scores.min() <= 0 or scores.max() > 1.00001:
        raise ValueError("Expected softmax probabilities")
    steps, chars, confidence, alternatives = [], [], [], []
    previous = None
    for index, (idx, score) in enumerate(zip(best.tolist(), scores.tolist(), strict=True)):
        step = [(idx, score)]
        if score < .998:
            row = probabilities[index].copy()
            row[idx] = -1
            for _ in range(2):
                other = int(row.argmax())
                p = float(row[other])
                if p < .002:
                    break
                step.append((other, p))
                row[other] = -1
        if len(step) > 1:
            alternatives.append([index, [[alphabet[j], round(p, 6)] for j, p in step]])
        if idx and idx != previous:
            chars.append(alphabet[idx])
            confidence.append(score)
        previous = idx
        steps.append(step)
    return {"greedy": "".join(chars).strip(),
            "confidence": round(sum(confidence)/len(confidence), 6) if confidence else 0.,
            "paths": character_paths(steps, alphabet), "frames": alternatives}
