"""Run a single enhanced OCR pipeline and score every selected table from scratch."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from functools import partial
from html import escape
import subprocess
import sys

from PIL import Image, ImageOps

from cell_ocr import table_digest
from run_benchmark import (ROOT, WORDS_SHA256, emit, ocr, predict, prepare, read_json,
                           sha, stage_config, words, write_json)
from run_table_ocr import venv_python
from .benchmark import METRICS, current_cells, ground_truth, score_cells, summarize
from .candidate_fusion import combine
from .cell_metrics import CELL_FIELDS, aggregate_cells, cell_scores, percent
from .character_fusion import refine
from .character_marks import point_candidates
from .export import html_document, write_csv
from .fusion import fuse
from .layout_refinement import refine_layout
from .visualization import draw_cells


def first_pass(sample, *, raw, out, features):
    name = sample["id"]
    filename = name + ".json"
    prediction = read_json(raw / "predictions" / filename)
    tokens = read_json(raw / "ocr" / filename)
    if prediction["id"] != name or tokens["id"] != name:
        raise ValueError(f"Prediction ID mismatch for {name}")
    source = prediction["current"]
    error = source.get("error") or tokens.get("error")
    if error:
        return error
    with Image.open(sample["image"]) as image:
        if not list(image.size) == prediction["image_size"] == tokens["image_size"]:
            raise ValueError(f"Image coordinate mismatch for {name}")
        try:
            table = fuse(source["objects"], tokens["tokens"], .5, features=features, image=image)
        except ValueError as exc:
            return str(exc)
    write_json(out / "first-pass" / filename, {"id": name, "table": table})
    return None


def read_candidates(directory, sample, table):
    name = sample["id"]
    local = read_json(directory / (name + ".json"))
    if (local["id"] != name or local["image_sha256"] != sample["image_sha256"]
            or local["table_sha256"] != table_digest(table)):
        raise ValueError(f"Stale candidates for {name} in {directory}")
    return local


def cell_pass(sample, *, out, candidates):
    filename = sample["id"] + ".json"
    table = read_json(out / "first-pass" / filename)["table"]
    local = read_candidates(candidates, sample, table)
    write_json(out / "before-character" / filename,
               {"id": sample["id"], "table": combine(table, local["candidates"])})


def evaluate(sample, *, raw, out, tables, characters, layout, errors, word_hashes, paired=False):
    name = sample["id"]
    filename = name + ".json"
    error = errors.get(name)
    table = None
    if sha(sample["image"]) != sample["image_sha256"]:
        raise ValueError(f"Image changed during run for {name}")
    ocr_record = read_json(raw / "ocr" / filename)
    tokens = ocr_record.get("tokens", [])
    folder = out / "combined"
    with Image.open(sample["image"]) as source:
        image = ImageOps.exif_transpose(source)
        if not error:
            table = read_json(tables / filename)["table"]
            if characters:
                local = read_candidates(characters, sample, table)
                points = point_candidates(image, table["cells"])
                table = refine(table, local["rows"], points)
            if layout:
                table = refine_layout(table, tokens, image)
            write_csv(folder / (name + ".csv"), table)
            (folder / (name + ".html")).write_text(html_document(name, table), encoding="utf-8")
        cells = current_cells(table["cells"]) if table else []
        draw_cells(image, table["cells"] if table else [], tokens, folder / (name + "_overlay.png"), error=error)

    if paired:
        original = read_json(raw / "predictions" / filename)["current"]
        old_cells = []
        if not original.get("error") and not ocr_record.get("error"):
            try:
                old_cells = fuse(original["objects"], tokens, .5)["cells"]
            except ValueError:
                pass  # Missing detections count as zero matches on the same reference.
    # Only the evaluator reads labels. No previous scores or fused tables are inputs.
    reference = raw / "words" / filename
    if sha(reference) != word_hashes[name] or sha(sample["xml"]) != sample["xml_sha256"]:
        raise ValueError(f"Reference changed for {name}")
    truth, stats = ground_truth(sample["xml"], read_json(reference))
    metrics = score_cells(truth, cells)
    row = {"index": sample["index"], "id": name, "error": error, "metrics": metrics,
           "cell_scores": cell_scores(truth, cells),
           "category": "complex" if stats["num_spanning_cells"] else "simple"}
    if paired:
        row["original"] = cell_scores(truth, old_cells)
    write_json(folder / filename, {**row, "table": table})
    return row


def run_candidate_worker(stage, manifest, tables, dest, threads, *extra):
    subprocess.run([str(venv_python(".venv-ocr-v6")), "-u", "-X", "utf8",
                    str(ROOT / f"{stage}_ocr.py"), "--manifest", str(manifest),
                    "--tables", str(tables), "--out", str(dest), "--threads", str(threads), *extra],
                   cwd=ROOT, check=True)


def validation_candidates(stage, manifest, tables, dest, args, size):
    # The first worker initializes and checks the shared configuration before
    # any disjoint ranges start. Existing candidate files are checked on resume.
    run = partial(run_candidate_worker, stage, manifest, tables, dest, args.threads)
    run("--count", "1")
    if size == 1:
        return
    width = (size - 2) // args.workers + 1
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(run, "--start", str(start), "--count", str(min(width, size-start+1)))
                 for start in range(2, size+1, width)]
        for task in tasks:
            task.result()


def checked_config(path, manifest):
    config = read_json(path)
    if config["manifest_sha256"] != sha(manifest):
        raise ValueError(f"Cache manifest mismatch in {path}")
    return config


def run_batch(pool, action, samples, label):
    records = []
    for i, result in enumerate(pool.map(action, samples, chunksize=4), 1):
        records.append(result)
        if i % 25 == 0 or i == len(samples):
            emit(f"{label} {i}/{len(samples)}")
    return records


def run_enhanced(args):
    out = args.out
    validation = args.stage == "validation"
    reuse = [p.resolve() for p in args.reuse_cache or []]
    # Raw preparation / prediction / OCR can run separately on the frozen
    # validation manifest. Recheck the manifest and stage configs below.
    prepared = (validation and (out / "manifest.json").is_file()
                and all(p.name in {"manifest.json", "images", "words", "words-provenance.json",
                                   "predictions", "predict-config.json", "ocr", "ocr-batches",
                                   "ocr-config.json", "ocr-metadata.json"} for p in out.iterdir())
                and all(not (out / d).exists() or (out / config).is_file()
                        for d, config in [("ocr", "ocr-config.json"), ("predictions", "predict-config.json")]))
    if out.exists() and any(out.iterdir()) and (
            reuse or (not prepared and not (out / "enhanced-config.json").is_file())
            or (out / "测试结果.html").exists()):
        raise ValueError("Enhanced benchmark requires a new --out directory")
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in reuse):
        raise ValueError("Keep --out separate from the input caches")
    out.mkdir(parents=True, exist_ok=True)
    emit(f"Enhanced benchmark output: {out}")
    prepare(args)
    manifest = out / "manifest.json"
    samples = read_json(manifest)["samples"]
    options = {"postprocess": args.postprocess, "cell_ocr": args.cell_ocr,
               "character_ocr": args.character_ocr, "layout_refine": args.layout_refine}
    raw = reuse[0] if reuse else out
    if reuse:
        emit("Replaying frozen model predictions; inference threads are unchanged.")
        if sha(raw / "manifest.json") != sha(manifest):
            raise ValueError("Cached images, annotations or sampling differ from this run")
    else:
        # Only an interrupted run with the same options may reuse its own model outputs.
        stage_config(args, "enhanced", {**options, "threads": args.threads, "runner_sha256": sha(__file__)})
        if not validation or not (out / "words-provenance.json").exists():
            words(args)
        if validation:
            # Release Torch memory before starting concurrent local OCR workers.
            subprocess.run([sys.executable, "-u", "-X", "utf8", str(ROOT / "run_benchmark.py"),
                            "predict", "--current-only", "--threads", str(args.threads),
                            "--out", str(out)], check=True, cwd=ROOT)
        else:
            predict(args)
        ocr(args)

    config = {**options, "manifest_sha256": sha(manifest), "workers": args.workers,
              "reuse_cache": [str(p) for p in reuse],
              "predict": checked_config(raw / "predict-config.json", manifest),
              "ocr": checked_config(raw / "ocr-config.json", manifest)}
    if config["predict"]["threshold"] != .5 or config["ocr"]["scale"] != 2.:
        raise ValueError("Expected a 0.5 detection threshold and 2x OCR scale")
    provenance = read_json(raw / "words-provenance.json")
    if (provenance["archive_sha256"] != WORDS_SHA256
            or set(provenance["files"]) != {s["id"] for s in samples}):
        raise ValueError("Official words archive or IDs differ")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        task = partial(first_pass, raw=raw, out=out, features=args.postprocess)
        failures = run_batch(pool, task, samples, "Postprocessing")
        errors = {s["id"]: e for s, e in zip(samples, failures, strict=True) if e}
        eligible = [s for s in samples if s["id"] not in errors]
        # Failed predictions receive zero scores, but have no crops for local OCR.
        if errors:
            manifest = out / "eligible.json"
            write_json(manifest, {"samples": eligible})
        tables = out / "first-pass"
        characters = None
        for i, stage in enumerate(("cell", "character"), 1):
            if not eligible or not getattr(args, stage + "_ocr"):
                break
            dest = reuse[i] if reuse else out / (stage + "-candidates")
            if validation:
                validation_candidates(stage, manifest, tables, dest, args, len(eligible))
            elif not reuse:
                run_candidate_worker(stage, manifest, tables, dest, args.threads)
            config[stage] = checked_config(dest / "config.json", manifest)
            if stage == "cell":
                task = partial(cell_pass, out=out, candidates=dest)
                run_batch(pool, task, eligible, "Cell fusion")
                tables = out / "before-character"
            else:
                characters = dest
        write_json(out / "config.json", config)
        (out / "combined").mkdir(exist_ok=True)
        task = partial(evaluate, raw=raw, out=out, tables=tables, characters=characters,
                       layout=args.layout_refine, errors=errors, word_hashes=provenance["files"],
                       paired=validation)
        results = run_batch(pool, task, samples, "Official scoring")
    report(out, results, config)


def report(out, results, config):
    manifest = read_json(out / "manifest.json")
    summary = summarize(results, manifest["count"])
    paired = "original" in results[0]
    if paired:
        summary["original"] = aggregate_cells([row["original"] for row in results])
    if paired and summary["all"]["reference_cells"]:
        from .paired_cells import paired_intervals
        pairs = [{"id": row["id"], "scores": {"original": row["original"], "latest": row["cell_scores"]}}
                 for row in results]
        summary["paired"] = paired_intervals(pairs, [("latest", "original", "latest")])["latest"]
        summary["paired"]["delta_pp"] = (100 * (summary["all"]["matched_cells"] -
                                               summary["original"]["matched_cells"])
                                           / summary["all"]["reference_cells"])
    write_json(out / "summary.json", summary)
    with (out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        original = ["original_" + k for k in CELL_FIELDS] if paired else []
        writer.writerow(["index", "id", "category", *CELL_FIELDS, *original, *METRICS, "error"])
        for row in results:
            writer.writerow([row["index"], row["id"], row["category"],
                             *(row["cell_scores"][k] for k in CELL_FIELDS),
                             *(row["original"][k] for k in CELL_FIELDS if paired),
                             *(row["metrics"][k] for k in METRICS), row["error"]])
    rows = []
    for key, title in (("all", "全部"), ("simple", "简单表"), ("complex", "复杂表")):
        group = summary[key]
        if group["num_tables"]:
            values = "".join(f"<td>{group[k]:.2%}</td>" for k in METRICS)
            rows.append(f'<tr><td>{title}</td><td>{percent(group["cell_match"])}</td>'
                        f'<td>{group["matched_cells"]}/{group["reference_cells"]}</td>'
                        f'<td>{percent(group["cell_f1"])}</td><td>{group["exact_tables"]}/{group["num_tables"]}</td>'
                        f'{values}<td>{group["failures"]}</td></tr>')
    steps = [*config["postprocess"]]
    steps.extend(name for name in ("cell_ocr", "character_ocr", "layout_refine") if config[name])
    mode = "复用模型预测和候选，重新融合并评分" if config["reuse_cache"] else "从原图运行模型并评分"
    path = out / "测试结果.html"
    split = "验证集" if paired else "测试集"
    comparison = (f'<p>同图原版 OCR 的非空单元格匹配率为 {percent(summary["original"]["cell_match"])}。</p>'
                  if paired else "")
    path.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>表格识别测试结果</title><style>body{{max-width:950px;margin:48px auto;color:#18364a;
font:17px/1.8 system-ui}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;
border:1px solid #bac7d1;text-align:right}}th{{background:#edf4f8}}a{{color:#126596}}</style>
<h1>PubTables-1M 表格识别测试</h1>
<p>{split} {manifest['count']} 张，随机种子 {manifest['seed']}。{mode}。</p>
<p>主指标为非空单元格完全匹配率。行列跨度和文本完全一致才算匹配，分母为全部标注非空格。合并格只计一次。</p>{comparison}
<p>启用步骤为 {escape(' → '.join(steps))}。</p>
<table><tr><th>分组</th><th>匹配率</th><th>匹配 / 标注</th><th>单元格 F1</th><th>全对 / 总数</th><th>AccCon</th><th>GriTS Top</th>
<th>GriTS Con</th><th>GriTS Loc</th><th>失败</th></tr>{''.join(rows)}</table>
<p>AccCon 按整表内容严格匹配，保留空格和换行。运行失败的图片计入分母。GriTS 表示平均相似度。</p>
<a href="metrics.csv">逐表分数</a> · <a href="combined/">逐表预测和识别框图</a> ·
<a href="summary.json">汇总与置信区间</a> · <a href="config.json">运行配置</a> ·
<a href="manifest.json">样本名单</a></html>""", encoding="utf-8")
    total = summary["all"]
    emit(f'Nonempty cell match {total["matched_cells"]}/{total["reference_cells"]} = {percent(total["cell_match"])}')
    emit(f'AccCon {total["exact_tables"]}/{total["num_tables"]} = {total["acc_con"]:.2%}, '
         f'failures {total["failures"]}. Report: {path}')
