"""Score a completed 1,000-table run. Imported by no recognition component."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import numpy as np

from enhance_stages import checked, PARENTS, source_hashes
from enhancement_report import DEFAULT_REPORT, TEMPLATE, published, report
from preprocess_ocr import MANIFEST, validation
from run_benchmark import ROOT, WORDS_SHA256, emit, read_json, sha, write_json
from run_table_ocr import venv_python
from table_readout import check
from tatr_ocr.benchmark import ground_truth
from tatr_ocr.cell_metrics import cell_scores
from tatr_ocr.preprocessing_metrics import compact, symbols, group_by_reference, raw_metrics
from tatr_ocr.table_diagnostics import diagnose
from third_party.tatr import grits


def freeze(out, cache):
    """Lock all predictions before loading a single reference transcription."""
    samples = validation(cache)
    jobs = read_json(out/"images.json")["samples"]
    check([{k: s[k] for k in ("index", "id", "image", "image_sha256")} for s in samples] == jobs,
          "Unexpected inference inputs")
    ids = {s["id"] for s in samples}
    check(len(ids) == 1000, "Duplicate ids")
    config = read_json(out/"enhancement-config.json")
    check(config["sources"] == source_hashes(), "Prediction code drift")
    for key, filename in (("raw", "readout.json"), ("structure", "structure.json"),
                          ("readout", "readout-config.json")):
        check(config[key] == sha(out/filename), filename)
    ocr = read_json(out/"readout-config.json")
    check(ocr["images"] == {s["id"]: s["image_sha256"] for s in samples}, "Input drift")
    expected = read_json(ROOT/"docs/ocr-preprocessing/config.json")
    check(ocr["models"] == expected["raw"]["ocr"]["models"] and ocr["versions"] == expected["raw"]["versions"],
          "Unexpected model version")
    check(ocr["scale"] == 1 and ocr["threads"] == config["threads"], "Different readout settings")
    receipts = {}
    for stage in ("readout", "structure", *PARENTS):
        hashes = read_json(out/(stage+".json"))
        check(set(hashes) == ids, f"Incomplete {stage}")
        receipts[stage] = hashes
    provenance = read_json(cache/"words-provenance.json")
    check(provenance["archive_sha256"] == WORDS_SHA256 and set(provenance["files"]) == ids,
          "Changed reference annotations")
    specs = {k: v for k, v in expected["predict"].items() if k in
             ("model_id", "model_revision", "files", "current_resize", "threshold")}
    check(all(read_json(cache/"predict-config.json")[k] == v for k, v in specs.items()), "TATR drift")
    sources = config["sources"] | {p: sha(ROOT/p) for p in
              ("score_enhanced_table.py", "enhancement_report.py", "third_party/tatr/grits.py",
               "third_party/tatr/eval.py", TEMPLATE.relative_to(ROOT).as_posix())}
    settings = dict(validation_manifest=sha(MANIFEST), word_archive=WORDS_SHA256,
                    weights=ocr["models"], ocr_versions=ocr["versions"], threads=ocr["threads"],
                    input_scale=1, tatr=specs, final_recipe="BCDE", sources=sources,
                    scoring_versions={p: version(p) for p in ("numpy", "pillow", "PyMuPDF")},
                    receipts={k: sha(out/(k+".json")) for k in receipts})
    _, prev = published()
    tasks = [(s, {p: h[s["id"]] for p, h in receipts.items()}, provenance["files"][s["id"]],
              prev[s["id"]]) for s in samples]
    return tasks, settings


def alphabet(python, settings):
    model = "PP-OCRv6_rec_small.onnx"
    check(sha(ROOT/"models/ocr-v6"/model) == settings["weights"][model], "Wrong recognition alphabet")
    script = ("from character_ocr import ROOT, CharacterReader; import json; "
              "print(json.dumps(CharacterReader(ROOT/'models/ocr-v6/PP-OCRv6_rec_small.onnx',1).alphabet))")
    data = subprocess.check_output([python, "-B", "-X", "utf8", "-c", script], cwd=ROOT, text=True)
    return frozenset("".join(json.loads(data)))


def span(cell):
    return tuple(sorted(cell["row_nums"])), tuple(sorted(cell["column_nums"]))


def location(cell):
    return [min(cell["row_nums"])+1, min(cell["column_nums"])+1]


def body(s):
    return "".join(ch for ch in s if not symbols(ch))


def single_character(cases):
    """One insertion, omission or substitution in exactly one aligned cell."""
    if len(cases) != 1:
        return 0
    a, b = cases[0][2], cases[0][-1]
    if len(a) == len(b):
        return int(sum(u != v for u, v in zip(a, b)) == 1)
    if abs(len(a)-len(b)) != 1:
        return 0
    short, long = sorted((a, b), key=len)
    i = next((j for j, (u, v) in enumerate(zip(short, long)) if u != v), len(short))
    return int(short[i:] == long[i+1:])


def differences(truth, raw, enhanced, final):
    cells = sorted(truth, key=span)
    before = group_by_reference(cells, raw)
    after = group_by_reference(cells, enhanced)
    expected = [compact(c["cell_text"]) for c in cells]
    fixed = broken = 0
    cases = {"ocr": [], "fixed": [], "table": []}
    for c, a, b, t in zip(cells, before, after, expected, strict=True):
        fixed += int(bool(t) and a != t == b)
        broken += int(bool(t) and a == t != b)
        if t != b or a != t:
            cases["ocr" if t != b else "fixed"].append([*location(c), t, a, b])
    if after == expected:
        kind = "exact"
    elif "".join(after) == "".join(expected):
        kind = "boundary"
    elif all(body(y) == body(t) for y, t in zip(after, expected)):
        kind = "symbols"
    else:
        kind = "other"
    actual = sorted(final, key=span)
    same = list(map(span, cells)) == list(map(span, actual))
    if same:
        for g, p in zip(cells, actual, strict=True):
            if g["cell_text"] != p["text"]:
                cases["table"].append([*location(g), g["cell_text"], p["text"]])
    else:
        cases["layout"] = {"reference_only": sorted(set(map(span, cells))-set(map(span, actual))),
                           "predicted_only": sorted(set(map(span, actual))-set(map(span, cells)))}
    return dict(ocr_kind=kind, ocr_wrong=len(cases["ocr"]), ocr_fixed=fixed, ocr_broken=broken,
                ocr_one_edit=single_character(cases["ocr"]), final_one_edit=single_character(cases["table"]),
                wrong_cells=len(cases["table"]) if same else -1), cases


def initialize(vocab):
    global VOCAB
    VOCAB = vocab


def score(job, *, out, cache):
    sample, hashes, words_hash, prev = job
    name = sample["id"]
    fn = name+".json"
    data = {p: checked(out, p, name, h) for p, h in hashes.items()}
    check(sha(sample["image"]) == sample["image_sha256"], name)
    check(all(v["image_sha256"] == sample["image_sha256"] for v in data.values()), name)
    check(data["structure"]["prediction_sha256"] == sha(cache/"predictions"/fn), name)
    for stage, parents in PARENTS.items():
        check(data[stage]["parents"] == {k: hashes[k] for k in parents}, name)
    words = cache/"words"/fn
    check(sha(words) == words_hash and sha(sample["xml"]) == sample["xml_sha256"], name)
    truth, stats = ground_truth(sample["xml"], read_json(words))
    reference = "".join(compact(c["cell_text"]) for c in truth)
    raw = data["readout"]["tokens"]
    enhanced, final = data["enhanced"], data["final"]
    tokens, cells = enhanced["tokens"], final["table"]["cells"]
    first, improved = raw_metrics(truth, raw), raw_metrics(truth, tokens)
    before = grits.cells_to_grid(truth, "cell_text")
    after = grits.cells_to_grid(cells, "text")
    exact = int(grits.grits_con(np.asarray(before, dtype=object), np.asarray(after, dtype=object))[0] == 1.)
    check(exact == int(before == after), f"Content grid mismatch for {name}")
    counts = cell_scores(truth, cells)
    detail, cases = differences(truth, raw, tokens, cells)
    row = dict(index=sample["index"], id=name, category="complex" if stats["num_spanning_cells"] else "simple",
               raw_exact=first["ocr_exact"], raw_cells=first["ocr_exact_cells"],
               raw_missing=first["symbol_missing"], raw_extra=first["symbol_extra"],
               previous_exact=int(prev["acc_con"]), previous_matched=int(prev["matched_cells"]),
               reference_cells=counts["reference_cells"], matched_cells=counts["matched_cells"],
               acc_con=exact, **improved, **diagnose(truth, cells, exact), **detail,
               unknown_alphabet=int(not set(reference).issubset(VOCAB)),
               replacement_char=int("\ufffd" in reference), changed=len(enhanced["changes"]),
               actions=json.dumps(enhanced["counts"], separators=(",", ":"), sort_keys=True),
               review=len(enhanced["review"]), templates=enhanced["templates"], local_probes=enhanced["local_probes"],
               reviewed_cells=final["reviewed_cells"])
    audit = out/"audit"/fn
    write_json(audit, {"id": name, "differences": cases, "receipt": hashes})
    example = {k: cases[k][:3] for k in ("ocr", "fixed", "table")}
    example.update(image=Path(sample["image"]).resolve().as_uri(), audit=audit.resolve().as_uri(),
                   enhanced=(out/"enhanced"/fn).resolve().as_uri(), final=(out/"final"/fn).resolve().as_uri())
    return row, example, final["cache_hits"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    p.add_argument("--html", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--ocr-python", type=Path, default=venv_python(".venv-ocr-v6"))
    args = p.parse_args()
    tasks, config = freeze(args.out, args.cache)
    vocab = alphabet(args.ocr_python, config)
    rows, cases, hits = [], {}, []
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(vocab,)) as pool:
        fn = partial(score, out=args.out, cache=args.cache)
        for i, (row, example, cached) in enumerate(pool.map(fn, tasks), 1):
            rows.append(row)
            cases[row["id"]] = example
            hits.append(cached)
            if i == 1 or i % 50 == 0:
                emit(f"Scored {i}/{len(tasks)}")
    config["cached_tables"] = dict(zip(("local", "first_views", "additional_views"),
                                        map(sum, zip(*hits, strict=True)), strict=True))
    summary = report(rows, args.report, config, args.html or args.out/"report.html", cases)
    emit(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
