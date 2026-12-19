"""Optional downstream inference cache. Never consume previous scores or final text."""
from run_benchmark import ROOT, read_json, sha
from table_readout import check


def configure(folders, threads):
    if not folders:
        return None
    native, extra = folders
    expected = read_json(ROOT/"docs/ocr-recheck/config.json")
    config = expected["extra"]
    check(sha(extra/"extra.json") == expected["additional_predictions"], "Unknown crop cache")
    check(config == read_json(extra/"extra-config.json"), "Changed crop configuration")
    check(config["script"] == sha(ROOT/"recheck_ocr.py"), "Changed recheck code")
    check(config["source"] == sha(native/"pipeline.json"), "Changed cached pipeline")
    pipeline = read_json(native/"pipeline.json")
    for stage in ("cell", "character"):
        spec = pipeline[stage]
        check(spec["threads"] == threads and spec["model_sha256"] == sha(ROOT/"models/ocr-v6"/spec["model"]),
              "Changed local OCR model or thread count")
    check(pipeline["cell"]["crop_sha256"] == sha(ROOT/"tatr_ocr/cell_crop.py"), "Changed crop reader")
    check(pipeline["cell"]["worker_sha256"] == sha(ROOT/"cell_ocr.py"), "Changed cell reader")
    for p, digest in pipeline["character"]["source_sha256"].items():
        check(sha(ROOT/p) == digest, p)
    return native, extra, read_json(extra/"extra.json")


def load(cache, assigned):
    if not cache:
        return {}
    native, extra, fingerprints = cache
    name = assigned["id"]
    fn = name+".json"
    path = extra/"extra"/fn
    check(sha(path) == fingerprints[name], path)
    late = read_json(path)
    files = [native/d/"native"/fn for d in ("raw", "first", "local")]
    check(late["source"] == [sha(p) for p in files], name)
    raw, first, local = map(read_json, files)
    check(raw["id"] == first["id"] == local["id"] == late["id"] == name, name)
    check(assigned["image_sha256"] == raw["image_sha256"], "Cache image mismatch")
    if [c["bbox"] for c in first["table"]["cells"]] != [c["bbox"] for c in assigned["table"]["cells"]]:
        return {}
    return {"local": local["candidates"], "original": local["rows"], "additional": late["views"]}


def identical_views(selected, saved, exclude=()):
    """Compare the *entire ordered invocation*, never individual candidates.

    Same image, cell rectangles, extraction and enhancement functions are
    checked before use. A change in batch order can change the model padding.
    """
    if saved is None:
        return None
    seen, tasks = set(exclude), []
    for i, priority, lines in selected:
        if i in seen:
            continue
        seen.add(i)
        tasks.append((i, priority, [box for box, _ in lines]))
    if len(tasks) != len(saved):
        return None
    rows = []
    for (i, priority, boxes), row in zip(tasks, saved):
        if i != row["index"] or boxes != [line["bbox"] for line in row["lines"]]:
            return None
        rows.append(dict(row, priority=priority))
    return rows
