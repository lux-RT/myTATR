"""Run paired inference on a held-out, one-table-per-article test sample."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

from run_benchmark import ROOT, WORDS_SHA256, emit, ocr, prepare, read_json, sha, stage_config, words
from .benchmark import check_config
from .validation import article


def freeze(args):
    out = args.out
    if (out / "测试结果.html").exists():
        raise ValueError("Final evaluation already complete. Choose a new --out directory.")
    if out.exists() and any(out.iterdir()) and not (out / "final-config.json").exists():
        raise ValueError("Use a new directory or resume the same final-test run")
    out.mkdir(parents=True, exist_ok=True)
    prepare(args)
    manifest = read_json(out / "manifest.json")
    if (manifest["split"] != "test" or manifest["overlap_articles"]
            or len({article(s["id"]) for s in manifest["samples"]}) != args.count):
        raise ValueError("Expected unique, previously unseen test papers")
    # Record the exact inference path. No prior prediction cache is accepted.
    files = ["run_benchmark.py", "run_table_ocr.py", "ocr_worker.py", "cell_ocr.py", "character_ocr.py"]
    files.extend(f"tatr_ocr/{name}.py" for name in (
        "validation", "benchmark", "cell_metrics", "enhanced_benchmark", "ocr_adapter",
        "fusion", "boundary", "assignment", "text_processing", "conflict", "cell_crop",
        "candidate_fusion", "context_consistency", "character_ctc", "character_fusion",
        "character_marks", "multiscale", "layout_refinement", "column_split", "visualization"))
    return stage_config(args, "final", {
        "split": "test", "count": args.count, "seed": args.seed,
        "threads": args.threads, "workers": args.workers, "postprocess": args.postprocess,
        "cell_ocr": args.cell_ocr, "character_ocr": args.character_ocr, "layout_refine": args.layout_refine,
        "source_sha256": {f: sha(ROOT / f) for f in files},
    })


def run_final(args):
    """The original and latest systems share detections and whole-image OCR."""
    emit(f"Independent test output: {args.out}")
    config = freeze(args)
    out = args.out
    # Separate process releases Torch memory before local readings and scoring.
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(subprocess.run, [
            sys.executable, "-u", "-X", "utf8", str(ROOT / "run_benchmark.py"),
            "predict", "--current-only", "--threads", str(args.threads), "--out", str(out)],
            cwd=ROOT, check=True), pool.submit(ocr, args)]
        if not (out / "words-provenance.json").is_file():
            tasks.append(pool.submit(words, args))
        for task in tasks:
            task.result()
    for path, expected in config["source_sha256"].items():
        check_config(sha(ROOT / path), expected)
    check_config(sha(out / "manifest.json"), config["manifest_sha256"])
    samples = read_json(out / "manifest.json")["samples"]
    provenance = read_json(out / "words-provenance.json")
    if (provenance["archive_sha256"] != WORDS_SHA256
            or set(provenance["files"]) != {s["id"] for s in samples}):
        raise ValueError("Reference archive or selected IDs differ")
    from .final_evaluation import evaluate_final
    evaluate_final(args, samples, provenance["files"], config)
