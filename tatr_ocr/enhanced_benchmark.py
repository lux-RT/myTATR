"""Run a single enhanced OCR pipeline and score every selected table from scratch."""
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from html import escape
import subprocess

from PIL import Image, ImageOps

from cell_ocr import table_digest
from run_benchmark import (ROOT, WORDS_SHA256, emit, ocr, predict, prepare, read_json,
                           sha, stage_config, words, write_json)
from run_table_ocr import venv_python
from .benchmark import METRICS, current_cells, ground_truth, score_cells, summarize
from .candidate_fusion import combine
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


def evaluate(sample, *, raw, out, tables, characters, layout, errors, word_hashes):
    name = sample["id"]
    filename = name + ".json"
    error = errors.get(name)
    table = None
    if sha(sample["image"]) != sample["image_sha256"]:
        raise ValueError(f"Image changed during run for {name}")
    tokens = read_json(raw / "ocr" / filename).get("tokens", [])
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
        draw_cells(image, cells, tokens, folder / (name + "_overlay.png"), error=error)

    # Only the evaluator reads labels. No previous scores or fused tables are inputs.
    reference = raw / "words" / filename
    if sha(reference) != word_hashes[name] or sha(sample["xml"]) != sample["xml_sha256"]:
        raise ValueError(f"Reference changed for {name}")
    truth, stats = ground_truth(sample["xml"], read_json(reference))
    metrics = score_cells(truth, cells)
    write_json(folder / filename, {"id": name, "table": table, "metrics": metrics, "error": error})
    return {"index": sample["index"], "id": name, "error": error, "metrics": metrics,
            "category": "complex" if stats["num_spanning_cells"] else "simple"}


def run_candidate_worker(stage, manifest, tables, dest, threads):
    subprocess.run([str(venv_python(".venv-ocr-v6")), "-u", "-X", "utf8",
                    str(ROOT / f"{stage}_ocr.py"), "--manifest", str(manifest),
                    "--tables", str(tables), "--out", str(dest), "--threads", str(threads)],
                   cwd=ROOT, check=True)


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
    reuse = [p.resolve() for p in args.reuse_cache or []]
    if out.exists() and any(out.iterdir()) and (
            reuse or not (out / "enhanced-config.json").is_file() or (out / "测试结果.html").exists()):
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
        words(args)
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
            if not reuse:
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
                       layout=args.layout_refine, errors=errors, word_hashes=provenance["files"])
        results = run_batch(pool, task, samples, "Official scoring")
    report(out, results, config)


def report(out, results, config):
    manifest = read_json(out / "manifest.json")
    summary = summarize(results, manifest["count"])
    write_json(out / "summary.json", summary)
    with (out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "id", "category", *METRICS, "error"])
        for row in results:
            writer.writerow([row["index"], row["id"], row["category"],
                             *(row["metrics"][k] for k in METRICS), row["error"]])
    rows = []
    for key, title in (("all", "全部"), ("simple", "简单表"), ("complex", "复杂表")):
        group = summary[key]
        if group["num_tables"]:
            values = "".join(f"<td>{group[k]:.2%}</td>" for k in METRICS)
            rows.append(f'<tr><td>{title}</td><td>{group["exact_tables"]}/{group["num_tables"]}</td>'
                        f'{values}<td>{group["failures"]}</td></tr>')
    steps = [*config["postprocess"]]
    steps.extend(name for name in ("cell_ocr", "character_ocr", "layout_refine") if config[name])
    mode = "复用模型预测和候选，重新融合并评分" if config["reuse_cache"] else "从原图运行模型并评分"
    path = out / "测试结果.html"
    path.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>表格识别测试结果</title><style>body{{max-width:950px;margin:48px auto;color:#18364a;
font:17px/1.8 system-ui}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;
border:1px solid #bac7d1;text-align:right}}th{{background:#edf4f8}}a{{color:#126596}}</style>
<h1>PubTables-1M 表格识别测试</h1>
<p>测试集 {manifest['count']} 张，随机种子 {manifest['seed']}。{mode}。</p>
<p>启用步骤为 {escape(' → '.join(steps))}。</p>
<table><tr><th>分组</th><th>全对 / 总数</th><th>AccCon</th><th>GriTS Top</th>
<th>GriTS Con</th><th>GriTS Loc</th><th>失败</th></tr>{''.join(rows)}</table>
<p>AccCon 按整表内容严格匹配，保留空格和换行。运行失败的图片计入分母。GriTS 表示平均相似度。</p>
<a href="metrics.csv">逐表分数</a> · <a href="combined/">逐表预测和识别框图</a> ·
<a href="summary.json">汇总与置信区间</a> · <a href="config.json">运行配置</a> ·
<a href="manifest.json">样本名单</a></html>""", encoding="utf-8")
    total = summary["all"]
    emit(f'AccCon {total["exact_tables"]}/{total["num_tables"]} = {total["acc_con"]:.2%}, '
         f'failures {total["failures"]}. Report: {path}')
