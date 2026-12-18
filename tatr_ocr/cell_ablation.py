"""Paired leave-one-out and forward-addition study on a fixed cropped-table sample."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import subprocess

from PIL import Image, ImageOps

from cell_ocr import table_digest
from run_benchmark import ROOT, DEFAULT_OUT, emit, read_json, sha, write_json
from run_table_ocr import venv_python
from .ablation_inputs import check_local, prepare_inputs
from .benchmark import check_config, current_cells, ground_truth, score_cells
from .candidate_fusion import combine
from .cell_metrics import nonempty, rates
from .character_fusion import refine
from .character_marks import point_candidates
from .fusion import FEATURES, fuse
from .layout_refinement import refine_layout
from .paired_cells import INTERVENTIONS, PAIRS, STAGES, report


def predict_arms(image, objects, tokens, first, local, characters, extra):
    """No access to labels or old scores. The nine-rule endpoint excludes layout refinement."""
    tables = {"original": fuse(objects, tokens, .5), "s4": first["full"]}
    for n in range(1, 4):
        tables[f"s{n}"] = fuse(objects, tokens, .5, features=FEATURES[:n], image=image)
    candidates = local["candidates"]
    tables["s5"] = combine(tables["s4"], candidates, policy="confidence")
    base = tables["s6"] = combine(tables["s4"], candidates)
    rows, plain = characters["rows"], extra["plain"]
    points = point_candidates(image, base["cells"])

    def selection(data):
        return [(r["index"], r["priority"], [line["bbox"] for line in r["lines"]]) for r in data]

    check_config(selection(rows), selection(plain))
    # Keep the character head, crop budget and pixel checks on both sides of #7.
    tables["greedy_plain"] = refine(base, plain, points, mode="greedy", enhanced=False, protect=False)
    tables["s7"] = refine(base, plain, points, enhanced=False, protect=False)
    tables["s8"] = refine(base, rows, points, protect=False)
    tables["nine"] = refine(base, rows, points)
    tables["layout"] = refine_layout(tables["nine"], tokens, image)

    check_config(set(extra["variants"]), set(first["variants"]) | {"local", "context"})
    for key in (*FEATURES, "local", "context"):
        arm = "no_" + key
        if key not in extra["variants"]:
            # The preparer checked equality of every input cell, including its geometry.
            tables[arm] = tables["nine"]
            continue
        record = extra["variants"][key]
        initial = first["variants"].get(key, first["full"])
        readings = record.get("candidates", candidates)
        if key == "local":
            check_config(readings, [])
        if key == "context":
            check_config(readings, candidates)
        previous = combine(initial, readings, policy="confidence" if key == "context" else "context")
        check_config(table_digest(previous), record["table_sha256"])
        tables[arm] = refine(previous, record.get("rows", rows),
                             point_candidates(image, previous["cells"]))
    tables["no_beam"] = refine(base, rows, points, mode="greedy")
    tables["no_enhancement"] = refine(base, plain, points, enhanced=False)
    tables["no_protection"] = tables["s8"]
    check_config(set(tables), set(STAGES) | {"no_" + k for k in INTERVENTIONS})
    return tables


def evaluate_arms(tables, truth):
    reference = nonempty(truth)
    matched, scores, changes = {}, {}, {}
    for key, table in tables.items():
        predictions = nonempty(table["cells"])
        hits = matched[key] = predictions & reference
        scores[key] = rates(hits.total(), reference.total(), predictions.total())
    for label, before, after in PAIRS:
        a, b = matched[before], matched[after]
        changes[label] = {"fixed": (b-a).total(), "broken": (a-b).total()}
    official = {k: score_cells(truth, current_cells(tables[k]["cells"]), reuse_grids=True)
                for k in ("original", "nine", "layout")}
    return scores, changes, official


def score_sample(job, *, paths, work, worker_hash, scoring_hash):
    sample, signature, word_hash = job
    raw, cells, chars = paths
    name = sample["id"]
    fn = name + ".json"
    source, supplement = work / "inputs" / fn, work / "extra" / fn
    inputs = [raw / "predictions" / fn, raw / "ocr" / fn, cells / fn, chars / fn]
    check_config((sha(source), sha(sample["image"])), (signature, sample["image_sha256"]))
    first, extra = read_json(source), read_json(supplement)
    check_config([first["id"], extra["id"], extra["inputs_sha256"], extra["worker_sha256"]],
                 [name, name, signature, worker_hash])
    check_config(first["hashes"], [sha(p) for p in inputs])
    word_path = raw / "words" / fn
    check_config([sha(word_path), sha(sample["xml"])], [word_hash, sample["xml_sha256"]])
    fingerprints = [signature, sha(supplement), word_hash, sample["xml_sha256"], scoring_hash]
    dest = work / "records" / fn
    if dest.is_file():
        stored = read_json(dest)
        if stored["input_sha256"] == fingerprints:
            check_config(stored["id"], name)
            return stored
    pred, text, local, chars = map(read_json, inputs)
    check_local(local, sample, first["full"])
    check_local(chars, sample, combine(first["full"], local["candidates"]))
    with Image.open(sample["image"]) as raw_image:
        tables = predict_arms(ImageOps.exif_transpose(raw_image), pred["current"]["objects"],
                              text["tokens"], first, local, chars, extra)
    # Freeze predictions before the first read of the ground-truth cells.
    truth, stats = ground_truth(sample["xml"], read_json(word_path))
    scores, changes, official = evaluate_arms(tables, truth)
    result = {"id": name, "index": sample["index"], "input_sha256": fingerprints,
              "category": "complex" if stats["num_spanning_cells"] else "simple",
              "scores": scores, "changes": changes, "official": official,
              "digests": {k: table_digest(tables[k]) for k in ("nine", "layout")},
              "ocr_counts": extra["counts"]}
    write_json(dest, result)
    return result


def supplement(work, cells, chars, workers):
    def run(index):
        subprocess.run([str(venv_python(".venv-ocr-v6")), "-u", "-X", "utf8",
                        str(ROOT / "ablation_ocr.py"), "--work", str(work), "--cells", str(cells),
                        "--chars", str(chars), "--start", str(index), "--stride", str(workers)],
                       cwd=ROOT, check=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, range(workers)))


def run_ablation(args):
    paths = tuple(p.resolve() for p in (args.reuse_cache or [
        DEFAULT_OUT, ROOT / "outputs/cell-pass-test", ROOT / "outputs/char-test-candidates"]))
    raw, cells, chars = paths
    work = args.out
    emit(f"Cell ablation output: {work}")
    manifest = read_json(raw / "manifest.json")
    check_config([manifest["split"], manifest["count"], manifest["seed"]], ["test", args.count, args.seed])
    samples = prepare_inputs(*paths, work, args.workers)
    selection = read_json(work / "selection.json")
    check_config([s["id"] for s in samples], [s["id"] for s in selection])
    words = read_json(raw / "words-provenance.json")["files"]
    jobs = [(s, item["inputs_sha256"], words[s["id"]]) for s, item in zip(samples, selection, strict=True)]
    sources = ["cell_ablation", "benchmark", "cell_metrics", "character_fusion",
               "character_marks", "layout_refinement", "column_split", "paired_cells"]
    worker_hash = sha(ROOT / "ablation_ocr.py")
    config = {"input_config": sha(work / "inputs-config.json"), "selection": sha(work / "selection.json"),
              "worker_sha256": worker_hash, "sources": {k: sha(ROOT / "tatr_ocr" / (k+".py")) for k in sources},
              "official": read_json(ROOT / "third_party/tatr/provenance.json")["files"]}
    path = work / "scoring-config.json"
    if path.exists():
        check_config(read_json(path), config)
    else:
        write_json(path, config)
    if any(not (work / "extra" / (s["id"] + ".json")).exists() for s in samples):
        supplement(work, cells, chars, args.workers)
    task = partial(score_sample, paths=paths, work=work, worker_hash=worker_hash, scoring_hash=sha(path))
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, record in enumerate(pool.map(task, jobs), 1):
            records.append(record)
            if i % 25 == 0 or i == len(samples):
                emit(f"Paired scores {i}/{len(samples)}")
    report(work, records, manifest)
