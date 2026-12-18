"""Score original and enhanced OCR on identical inputs, timing prediction only."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from time import perf_counter

from PIL import Image, ImageOps

from run_benchmark import ROOT, read_json, sha, stage_config, write_json
from .benchmark import check_config, current_cells, ground_truth, score_cells
from .candidate_fusion import combine
from .cell_metrics import nonempty, rates
from .character_fusion import refine
from .character_marks import point_candidates
from .enhanced_benchmark import checked_config, read_candidates, run_batch, validation_candidates
from .export import html_document, write_csv
from .fusion import fuse
from .layout_refinement import refine_layout
from .visualization import draw_cells


def detect(sample, *, out, features):
    """Save both initial assignments before loading any references."""
    name = sample["id"]
    fn = name + ".json"
    raw = [out / k / fn for k in ("predictions", "ocr")]
    prediction, ocr = map(read_json, raw)
    check_config([prediction["id"], ocr["id"], sha(sample["image"])],
                 [name, name, sample["image_sha256"]])
    source = prediction["current"]
    error = source.get("error") or ocr.get("error")
    times = {"structure": source["seconds"], "ocr": ocr.get("seconds", 0.)}
    result = {"id": name, "raw_sha256": [sha(p) for p in raw], "seconds": times}
    with Image.open(sample["image"]) as image:
        if not error and not list(image.size) == prediction["image_size"] == ocr["image_size"]:
            raise ValueError(f"Image size mismatch: {name}")
        # The legacy path uses unmodified token assignment. No local reads.
        for key, opts in (("original", {}), ("table", {"features": features, "image": image})):
            result[key], result[key + "_error"] = None, error
            start = perf_counter()
            if not error:
                try:
                    result[key] = fuse(source["objects"], ocr["tokens"], .5, **opts)
                except ValueError as exc:
                    result[key + "_error"] = str(exc)
            times[key + "_fusion"] = perf_counter() - start
    write_json(out / "first-pass" / fn, result)
    return result["table_error"]


def combine_local(sample, *, out):
    fn = sample["id"] + ".json"
    table = read_json(out / "first-pass" / fn)["table"]
    local = read_candidates(out / "cell-candidates", sample, table)
    start = perf_counter()
    combined = combine(table, local["candidates"])
    seconds = perf_counter() - start
    write_json(out / "before-character" / fn, {
        "id": sample["id"], "table": combined, "local": local["seconds"], "combine": seconds})


def finish(sample, first, image, tokens, out):
    """Run exactly the same character and layout refinement as --layout-refine."""
    times = first["seconds"]
    if first["table_error"]:
        times.update(local=0., combine=0., character=0., refine=0.)
        return None
    before = read_json(out / "before-character" / (sample["id"] + ".json"))
    check_config(before["id"], sample["id"])
    table = before["table"]
    chars = read_candidates(out / "character-candidates", sample, table)
    start = perf_counter()
    updated = refine(table, chars["rows"], point_candidates(image, table["cells"]))
    updated = refine_layout(updated, tokens, image)
    times.update(local=before["local"], combine=before["combine"], character=chars["seconds"],
                 refine=perf_counter() - start)
    return updated


def paired_scores(truth, old, new):
    """A reference can be fixed or broken at most once, including merged cells."""
    expected = nonempty(truth)
    hits, scores = [], []
    for cells in (old, new):
        predicted = nonempty(cells)
        hits.append(predicted & expected)
        scores.append({"cell_scores": rates(hits[-1].total(), expected.total(), predicted.total()),
                       "metrics": score_cells(truth, cells, reuse_grids=True)})
    return scores, (hits[1]-hits[0]).total(), (hits[0]-hits[1]).total()


def evaluate_pair(job, *, out):
    sample, word_hash = job
    name = sample["id"]
    fn = name + ".json"
    first = read_json(out / "first-pass" / fn)
    check_config(first["id"], name)
    check_config(first["raw_sha256"], [sha(out / k / fn) for k in ("predictions", "ocr")])
    check_config(sha(sample["image"]), sample["image_sha256"])
    tokens = read_json(out / "ocr" / fn).get("tokens", [])
    with Image.open(sample["image"]) as source:
        image = ImageOps.exif_transpose(source)
    tables = (first["original"], finish(sample, first, image, tokens, out))
    predictions = [current_cells(t["cells"]) if t else [] for t in tables]
    # Both versions have finished predicting. Only now read the reference.
    words = out / "words" / fn
    check_config([sha(words), sha(sample["xml"])], [word_hash, sample["xml_sha256"]])
    truth, stats = ground_truth(sample["xml"], read_json(words))
    scores, fixed, broken = paired_scores(truth, *predictions)
    times = first["seconds"]
    shared = times["structure"] + times["ocr"]
    row = {"id": name, "index": sample["index"], "fixed": fixed, "broken": broken,
           "category": "complex" if stats["num_spanning_cells"] else "simple", "seconds": times}
    for i, (mode, folder, error, stages) in enumerate((
            ("original", "original", first["original_error"], ("original_fusion",)),
            ("latest", "combined", first["table_error"], ("table_fusion", "local", "combine", "character", "refine")))):
        row[mode] = {**scores[i], "error": error, "seconds": shared + sum(times[k] for k in stages)}
        dest = out / folder
        write_json(dest / fn, {"id": name, **row[mode], "table": tables[i]})
        if tables[i]:
            write_csv(dest / (name + ".csv"), tables[i])
            (dest / (name + ".html")).write_text(html_document(name, tables[i]), encoding="utf-8")
        draw_cells(image, tables[i]["cells"] if tables[i] else [], tokens, dest / (name + "_overlay.png"), error=error)
    write_json(out / "records" / fn, row)
    return row


def evaluate_final(args, samples, word_hashes, config):
    from .final_results import report
    out = args.out
    manifest = out / "manifest.json"
    config = dict(config)
    for stage in ("predict", "ocr"):
        config[stage] = checked_config(out / (stage + "-config.json"), manifest)
    if config["predict"]["threshold"] != .5 or config["ocr"]["scale"] != 2.:
        raise ValueError("Unexpected inference settings")
    stage_config(args, "scoring", {"sources": {k: sha(ROOT / "tatr_ocr" / (k + ".py"))
                                               for k in ("final_evaluation", "final_results", "final_examples")}})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        task = partial(detect, out=out, features=args.postprocess)
        errors = run_batch(pool, task, samples, "Paired table reconstruction")
        eligible = [s for s, error in zip(samples, errors, strict=True) if not error]
        if len(eligible) != len(samples):
            manifest = out / "eligible.json"
            write_json(manifest, {"samples": eligible})
        for stage, folder in (("cell", "first-pass"), ("character", "before-character")):
            if not eligible:
                break
            dest = out / (stage + "-candidates")
            validation_candidates(stage, manifest, out / folder, dest, args, len(eligible))
            config[stage] = checked_config(dest / "config.json", manifest)
            if stage == "cell":
                run_batch(pool, partial(combine_local, out=out), eligible, "Cell fusion")
        write_json(out / "config.json", config)
        jobs = [(s, word_hashes[s["id"]]) for s in samples]
        records = run_batch(pool, partial(evaluate_pair, out=out), jobs, "Paired scoring")
    report(out, records)
