"""Train a compact character reader on Train only. Validation images never enter here."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from run_benchmark import read_json, sha, write_json
from specialist_glyphs import CLASSES, DIMS, DASH, Reader


def run(out, epochs, threads):
    seed = 20261219
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read_json(out/"examples.json")
    if (cfg["alphabet"] != CLASSES or cfg["size"] != DIMS or
            cfg["sha256"] != sha(out/"glyphs.bin") or cfg["corpus"]["split"] != "train"):
        raise ValueError("Character training data changed")
    data = np.memmap(out/"glyphs.bin", mode="c", dtype=np.uint8).reshape(-1, DIMS+2)
    train = torch.from_numpy(np.where(data[:, 1] == 0)[0])
    held = torch.from_numpy(np.where(data[:, 1] == 1)[0])
    matrix = torch.from_numpy(data)
    print("Examples:", len(train), "train,", len(held), "held out", flush=True)
    model = nn.Sequential(nn.Linear(DIMS, 192), nn.ReLU(), nn.Dropout(.1), nn.Linear(192, 96),
                          nn.ReLU(), nn.Linear(96, len(CLASSES)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0002)
    loss = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        correct = 0
        for indices in train[torch.randperm(len(train))].split(2048):
            rows = matrix.index_select(0, indices)
            x, y = rows[:, 2:].float()/255., rows[:, 0].long()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            cost = loss(logits, y)
            cost.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            correct += int((logits.argmax(1) == y).sum())
        schedule.step()
        print(epoch+1, "training accuracy", round(correct / len(train), 5), flush=True)
    model.eval()
    params = {"alphabet": np.asarray(CLASSES)}
    for j, layer in enumerate(m for m in model if isinstance(m, nn.Linear)):
        params[f"w{j}"] = layer.weight.detach().numpy().T.copy()
        params[f"b{j}"] = layer.bias.detach().numpy().copy()
    target = out/"glyph-reader.npz"
    np.savez_compressed(target, **params)
    reader = Reader(target)
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    with torch.inference_mode():
        for indices in held.split(2048):
            rows = matrix.index_select(0, indices)
            logits = model(rows[:, 2:].float()/255.)
            probs = logits.softmax(1).numpy()
            if not np.allclose(reader.predict(rows[:, 2:].numpy()), probs, atol=3e-5):
                raise ValueError("Reader export discrepancy")
            np.add.at(cm, (rows[:, 0].numpy(), probs.argmax(axis=1)), 1)
    count = cm.sum(axis=1)
    targets = list(range(len(DASH)))
    info = dict(corpus=cfg["corpus"], training_examples=len(train), heldout_examples=len(held),
                correct=int(cm.trace()), dash_examples=int(count[targets].sum()),
                dash_correct=int(cm.diagonal()[targets].sum()), labels=CLASSES, confusion=cm.tolist(),
                split="train, by paper SHA256 % 10, remainder zero held out",
                seed=seed, epochs=epochs, torch=torch.__version__, threads=threads,
                examples=cfg["sha256"], model_sha256=sha(target))
    write_json(out/"fit.json", info)
    print("Held-out accuracy", cm.trace()/cm.sum(), "dashes", info["dash_correct"], "/",
          info["dash_examples"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--threads", type=int, default=3)
    run(**vars(p.parse_args()))
