"""Common, resumable prediction stages. A stage cannot consume reference files."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from time import monotonic

from PIL import Image, ImageOps

from run_benchmark import ROOT, emit, read_json, sha, write_json
from table_readout import check


PARENTS = {"enhanced": ("structure", "readout"), "assigned": ("structure", "enhanced"),
           "final": ("assigned", "enhanced")}


def source_hashes():
    files = ["enhance_inputs.py", "enhance_cache.py", "table_readout.py", "enhance_stages.py", "table_enhance_worker.py",
             "run_enhanced_table.py", "recheck_ocr.py", "character_ocr.py", "cell_ocr.py",
             "preprocess_ocr.py", "third_party/tatr/postprocess.py"]
    files.extend(p.relative_to(ROOT).as_posix() for p in sorted((ROOT/"tatr_ocr").glob("*.py")))
    return {name: sha(ROOT/name) for name in files}


def checked(root, stage, name, digest):
    path = root/stage/(name+".json")
    check(sha(path) == digest, f"Changed output: {path}")
    data = read_json(path)
    check(data["id"] == name, path)
    return data


def single(job, *, root, phase, predict):
    sample, parents, previous = job
    name = sample["id"]
    dest = root/phase/(name+".json")
    check(sha(sample["image"]) == sample["image_sha256"], name)
    sources = [checked(root, stage, name, digest) for stage, digest in parents.items()]
    if dest.exists():
        if previous:
            check(sha(dest) == previous, dest)
        saved = read_json(dest)
        check(saved["id"] == name and saved["parents"] == parents and
              saved["image_sha256"] == sample["image_sha256"], dest)
    else:
        with Image.open(sample["image"]) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        for obj in sources:
            check(obj["image_size"] == list(image.size) and
                  obj["image_sha256"] == sample["image_sha256"], name)
        result = predict(image, *sources)
        result.update(id=name, parents=parents, image_sha256=sample["image_sha256"],
                      image_size=list(image.size))
        write_json(dest, result)
    return name, sha(dest)


def run_stage(root, phase, workers, threads, predict, initialize=None):
    samples = read_json(root/"images.json")["samples"]
    ids = {s["id"] for s in samples}
    check(len(ids) == len(samples) and ids, "Duplicate or missing images")
    config = {"sources": source_hashes(), "threads": threads, "readout": sha(root/"readout-config.json"),
              "structure": sha(root/"structure.json"), "raw": sha(root/"readout.json")}
    record = root/"enhancement-config.json"
    if record.exists():
        check(read_json(record) == config, "Code or inputs changed. Use a new output folder.")
    else:
        check(phase == "enhanced" and not (root/phase).exists(), "Missing settings")
        write_json(record, config)
    parents = {p: read_json(root/(p+".json")) for p in PARENTS[phase]}
    check(all(set(v) == ids for v in parents.values()), "Incomplete input stage")
    receipt = root/(phase+".json")
    previous = read_json(receipt) if receipt.exists() else {}
    if previous:
        check(set(previous) == ids, receipt)
    tasks = [(s, {p: v[s["id"]] for p, v in parents.items()}, previous.get(s["id"])) for s in samples]
    start = monotonic()
    hashes = {}
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(threads,)) as pool:
        fn = partial(single, root=root, phase=phase, predict=predict)
        for i, (name, digest) in enumerate(pool.map(fn, tasks), 1):
            hashes[name] = digest
            if i in (1, len(tasks)) or i % 25 == 0:
                emit(f"{phase} {i}/{len(tasks)} tables, {monotonic()-start:.1f}s")
    check(not previous or previous == hashes, f"{phase} output drift")
    write_json(receipt, hashes)
