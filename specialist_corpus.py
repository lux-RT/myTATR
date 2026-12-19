"""Build a local image/word training subset from a PubTables Train archive prefix."""
import argparse
import hashlib
from pathlib import Path
import re
import sqlite3
import tarfile

from run_benchmark import WORDS_SHA256, read_json, sha, write_json

NAME = re.compile(r"PMC[0-9]+_table_[0-9]+")
TRAIN = "PubTables-1M-Structure_Images_Train.tar.gz"


def entries(path, ending, partial=False):
    """Read archive members in memory. Never unpack using a member pathname."""
    # Small blocks avoid copying megabytes of remaining inflated JSON after
    # every 512-byte tar header on Python 3.12.
    with tarfile.open(path, mode="r|gz", bufsize=32*1024) as archive:
        try:
            for m in archive:
                archive.members.clear()
                filename = Path(m.name).name
                if m.isfile() and filename.endswith(ending) and 0 < m.size < 12_000_000:
                    name = filename[:-len(ending)]
                    if NAME.fullmatch(name):
                        yield name, archive, m
        except (EOFError, tarfile.ReadError):
            if not partial:
                raise


def prepare(data, images, out, validation, limit):
    names = data/"PubTables-1M-Structure_Filelists"/"train_filelist.txt"
    allowed = {Path(x.strip()).stem for x in names.read_text(encoding="utf8").splitlines()}
    blocked = {x["id"].split("_table_")[0] for x in read_json(validation)["samples"]}
    assert len(allowed) == 758849
    out.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(out/"training.db")
    db.execute("CREATE TABLE IF NOT EXISTS samples(id TEXT PRIMARY KEY, image BLOB, words BLOB)")
    keys = set()
    for name, archive, member in entries(images, ".jpg", partial=True):
        if name not in allowed or name.split("_table_")[0] in blocked:
            continue
        raw = archive.extractfile(member).read()
        if not raw.endswith(b"\xff\xd9"):
            continue
        db.execute("INSERT OR IGNORE INTO samples(id,image) VALUES(?,?)", (name, raw))
        keys.add(name)
        if len(keys) % 2000 == 0:
            db.commit()
            print("Training images", len(keys), flush=True)
        if len(keys) >= limit:
            break
    db.commit()
    assert keys == set(r[0] for r in db.execute("SELECT id FROM samples")) and keys
    words = data/"PubTables-1M-Structure_Table_Words.tar.gz"
    waiting = set(r[0] for r in db.execute("SELECT id FROM samples WHERE words IS NULL"))
    for k, (name, archive, member) in enumerate(entries(words, "_words.json"), 1):
        if not waiting:
            break
        if name in waiting:
            db.execute("UPDATE samples SET words=? WHERE id=?", (archive.extractfile(member).read(), name))
            waiting.remove(name)
        if k % 50000 == 0:
            db.commit()
            print("Scanned", k, "paired", len(keys)-len(waiting), flush=True)
    db.commit()
    db.close()
    if waiting:
        raise ValueError("Unmatched training IDs: "+str(len(waiting)))
    info = dict(split="train", count=len(keys), archive=TRAIN, image_bytes=images.stat().st_size,
                image_prefix_sha256=sha(images), word_archive_sha256=sha(words), allowed_sha256=sha(names),
                excluded_papers=len(blocked), ids_sha256=hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest())
    if info["word_archive_sha256"] != WORDS_SHA256:
        raise ValueError("Unexpected words archive")
    write_json(out/"corpus.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "images", "out", "validation"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--limit", type=int, default=18000)
    prepare(**vars(p.parse_args()))
