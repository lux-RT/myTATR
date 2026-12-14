"""Paired postprocessing comparisons on frozen current-pipeline predictions."""
import csv
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from html import escape
from pathlib import Path
from statistics import mean
from time import monotonic, perf_counter, sleep

from PIL import Image

from run_benchmark import ROOT, read_json, sha, verify_manifest, write_json
from .assignment import DEFAULT_WEIGHTS
from .benchmark import METRICS, check_config, current_cells, ground_truth, score_cells
from .conflict import slot_counts
from .export import html_document, write_csv
from .fusion import FEATURES, fuse
from .visualization import draw_cells


ARMS = {"A": (), "B": ("boundary",), "C": ("text",), "D": ("assignment",),
        "E": ("conflict",), "F": FEATURES}
NAMES = {"A": "原始 OCR", "B": "边界修正", "C": "文字拼接", "D": "文字归属",
         "E": "合并冲突", "F": "四项组合"}
OUTPUTS = (".json", ".csv", ".html", "_overlay.png")


def _configuration(cache, results, manifest):
    source = ROOT / "tatr_ocr"
    config = {
        "split": manifest["split"], "count": manifest["count"], "seed": manifest["seed"],
        "manifest_sha256": sha(cache / "manifest.json"),
        "arms": {k: list(v) for k, v in ARMS.items()},
        "assignment_weights": list(DEFAULT_WEIGHTS),
        "source_sha256": {f: sha(source / f) for f in (
            "ablation.py", "assignment.py", "benchmark.py", "boundary.py", "conflict.py",
            "export.py", "fusion.py", "text_processing.py", "visualization.py")},
        "official_sources": read_json(ROOT / "third_party/tatr/provenance.json"),
        "words_sha256": sha(cache / "words-provenance.json"),
        "scoring": "Official AccCon and GriTS, exact text, threshold 0.5, failures included",
    }
    for stage in ("predict", "ocr"):
        metadata = read_json(cache / f"{stage}-config.json")
        check_config(metadata["manifest_sha256"], config["manifest_sha256"])
        config[stage] = metadata
    path = results / "config.json"
    if path.exists():
        check_config(config, read_json(path))
    elif results.exists() and any(results.iterdir()):
        raise ValueError("Choose an empty experiment directory")
    else:
        write_json(path, config)
    return config


def _inputs(cache, name):
    return [cache / part / (name + ".json") for part in ("predictions", "ocr", "words")]


def _evaluate(sample, cache, results, word_hash):
    name = sample["id"]
    paths = _inputs(cache, name)
    hashes = [sha(p) for p in paths]
    if hashes[2] != word_hash:
        raise ValueError(f"Missing or changed official words for {name}")
    destination = results / "records" / (name + ".json")
    folder = results / "combined"
    if destination.is_file():
        saved = read_json(destination)
        check_config([saved["id"], saved["input_sha256"]], [name, hashes])
        if saved["arms"]["F"]["error"] or all((folder / (name + suffix)).is_file() for suffix in OUTPUTS):
            return saved

    prediction, ocr, words = map(read_json, paths)
    if prediction["id"] != name or ocr["id"] != name:
        raise ValueError(f"Input ID mismatch for {name}")
    truth, stats = ground_truth(sample["xml"], words)
    record = {"id": name, "category": "complex" if stats["num_spanning_cells"] else "simple",
              "input_sha256": hashes, "arms": {}}
    source = prediction["current"]
    failure = source.get("error") or ocr.get("error")
    with Image.open(sample["image"]) as image:
        if not failure and not (list(image.size) == prediction["image_size"] == ocr["image_size"]):
            raise ValueError(f"Image coordinate mismatch for {name}")
        image.load()
        for key, features in ARMS.items():
            table, error = None, failure
            start = perf_counter()
            if not error:
                try:
                    table = fuse(source["objects"], ocr["tokens"], features=features, image=image)
                except ValueError as exc:
                    error = str(exc)
            seconds = perf_counter() - start
            cells = current_cells(table["cells"]) if table else []
            metrics = score_cells(truth, cells, reuse_grids=True)
            counts = slot_counts(cells)
            area = table["rows"] * table["columns"] if table else 0
            anchors = {(min(c["row_nums"]), min(c["column_nums"])) for c in cells}
            arm = {"metrics": metrics, "error": error, "seconds": seconds,
                   "overlaps": sum(v > 1 for v in counts.values()), "holes": area - len(counts),
                   "duplicate_anchors": len(cells) - len(anchors),
                   "splits": len(table.get("split_token_indices", [])) if table else 0,
                   "unassigned": len(table["unassigned_tokens"]) if table else 0}
            record["arms"][key] = arm
            if key == "A" and (cache / "current" / (name + ".json")).exists():
                archived = read_json(cache / "current" / (name + ".json"))
                check_config([name, cells, metrics], [archived["id"], archived["cells"], archived["metrics"]])
                record["baseline_verified"] = True
            if key == "F" and table:
                write_json(folder / (name + ".json"), {"id": name, "table": table, "metrics": metrics})
                write_csv(folder / (name + ".csv"), table)
                (folder / (name + ".html")).write_text(html_document(name, table), encoding="utf-8")
                draw_cells(image, table["cells"], ocr["tokens"], folder / (name + "_overlay.png"))

    if hashes != [sha(p) for p in paths]:
        raise ValueError(f"Inputs changed during evaluation: {name}")
    write_json(destination, record)
    return record


def _summary(records, key):
    rows = [r["arms"][key] for r in records]
    changes = [r["arms"][key]["metrics"]["acc_con"] - r["arms"]["A"]["metrics"]["acc_con"]
               for r in records]
    return {
        "num_tables": len(rows), "failures": sum(bool(row["error"]) for row in rows),
        "exact_tables": sum(int(row["metrics"]["acc_con"]) for row in rows),
        "gained": changes.count(1), "lost": changes.count(-1),
        **{k: mean(row["metrics"][k] for row in rows) for k in METRICS},
        **{k + "_tables": sum(row[k] > 0 for row in rows)
           for k in ("overlaps", "holes", "duplicate_anchors", "splits")},
        "mean_postprocess_seconds": mean(row["seconds"] for row in rows),
    }


def _report(results, manifest, records):
    summary = {k: manifest[k] for k in ("split", "count", "seed", "population")}
    summary["groups"] = {key: _summary(records, key) for key in ARMS}
    summary["verified_archived_tables"] = sum(r.get("baseline_verified", False) for r in records)
    for category in ("simple", "complex"):
        subset = [r for r in records if r["category"] == category]
        if subset:
            summary[category] = {key: _summary(subset, key) for key in ARMS}
    with (results / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["id", "category", "arm", *METRICS, "overlaps", "holes", "duplicate_anchors",
                  "splits", "unassigned", "seconds", "error"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            for key, row in record["arms"].items():
                writer.writerow(dict(id=record["id"], category=record["category"], arm=key,
                                     **row, **row["metrics"]))
    rows = []
    for key, group in summary["groups"].items():
        cells = "".join(f'<td>{group[k]:.2%}</td>' for k in METRICS)
        rows.append(f'<tr><td>{key} {NAMES[key]}</td>{cells}<td>{group["overlaps_tables"]}</td>'
                    f'<td>{group["failures"]}</td><td>{group["gained"]} / {group["lost"]}</td></tr>')
    links = []
    for r in records:
        if not r["arms"]["F"]["error"]:
            name = escape(r["id"])
            links.append(f'<a href="combined/{name}.html">{name}</a>')
    split = "验证集" if manifest["split"] == "val" else "测试集"
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>后处理对照实验</title>
<style>body{{font:16px/1.7 system-ui;max-width:1050px;margin:3em auto;color:#16374c}}
table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;padding:9px;border-bottom:1px solid #ccd8dc}}
a{{display:inline-block;margin-right:1em;color:#086875}}</style>
<h1>后处理对照实验</h1><p>PubTables-1M {split} {len(records)} 张，随机种子 {manifest['seed']}。
各组共用结构与 OCR 输出，按原始文本严格评分，运行失败计零分。</p>
<table><tr><th>方案</th><th>AccCon</th><th>GriTS Top</th><th>Con</th><th>Loc</th>
<th>重叠表</th><th>失败</th><th>较 A 新增 / 丢失整表正确</th></tr>{''.join(rows)}</table>
<p><a href="metrics.csv">逐表指标</a><a href="summary.json">分组统计</a><a href="config.json">运行配置</a></p>
<h2>组合方案导出结果</h2>{' '.join(links)}</html>"""
    (results / "index.html").write_text(html, encoding="utf-8")
    write_json(results / "summary.json", summary)


def run_ablation(cache, results, workers=2, *, wait_for_inputs=False):
    cache, results = Path(cache).resolve(), Path(results).resolve()
    if cache.is_relative_to(results) or results.is_relative_to(cache):
        raise ValueError("Use separate directories for predictions and experiment outputs")
    manifest = verify_manifest(cache)
    words = read_json(cache / "words-provenance.json")["files"]
    samples = manifest["samples"]
    if not samples or set(words) != {s["id"] for s in samples}:
        raise ValueError("Words must cover exactly the selected IDs")
    _configuration(cache, results, manifest)
    print(f'Comparing {len(samples)} {manifest["split"]} tables in {results}', flush=True)
    records = {}
    pending = list(samples)
    active = set()
    last_progress = monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while pending or active:
            while pending and len(active) < workers * 2:
                sample = pending[0]
                if not all(p.is_file() for p in _inputs(cache, sample["id"])):
                    if not wait_for_inputs or monotonic() - last_progress > 1800:
                        raise ValueError(f'Missing inputs for {sample["id"]}')
                    break
                pending.pop(0)
                active.add(pool.submit(_evaluate, sample, cache, results, words[sample["id"]]))
            if not active:
                sleep(3)
                continue
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                record = future.result()
                records[record["id"]] = record
                last_progress = monotonic()
                if len(records) % 25 == 0 or len(records) == len(samples):
                    print(f'Compared {len(records)}/{len(samples)}', flush=True)
    _report(results, manifest, [records[s["id"]] for s in samples])
    print(f'Report: {results / "index.html"}', flush=True)
