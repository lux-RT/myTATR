"""Run both image-only recognition stages from one command."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from tatr_ocr.inputs import default_model_dir, resolve_images, validate_stems

ROOT = Path(__file__).resolve().parent


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="run_specialist.bat", description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--images", nargs="+", type=Path, help="One or more cropped table images")
    inputs.add_argument("--image-dir", type=Path, help="Read a directory (default: bundled samples)")
    parser.add_argument("--out", type=Path, help="Output directory (default: outputs/specialist-<timestamp>)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2, help="TATR and Small CPU threads")
    parser.add_argument("--tatr-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--ocr-python", type=Path, default=ROOT / ".venv-ocr-v6/Scripts/python.exe")
    parser.add_argument("--model-dir", type=Path, default=default_model_dir(ROOT), help="TATR weights")
    parser.add_argument("--directml-dir", type=Path, help="Optional onnxruntime-directml directory for Medium")

    # An untracked path override lets linked worktrees share existing environments.
    local = ROOT / "run_specialist.local.json"
    if local.is_file():
        try:
            paths = json.loads(local.read_text(encoding="utf-8-sig"))
            keys = {"tatr_python", "ocr_python", "model_dir", "directml_dir"}
            if not isinstance(paths, dict) or paths.keys() - keys:
                parser.error(f"Expected only these paths in {local}: {sorted(keys)}")
            parser.set_defaults(**{k: ROOT / v for k, v in paths.items()})
        except (OSError, ValueError, TypeError) as exc:
            parser.error(f"{local}: {exc}")

    args = parser.parse_args(argv)
    if not (1 <= args.workers <= 32 and 1 <= args.threads <= 64):
        parser.error("Expected 1-32 workers and 1-64 threads")
    if args.images is None and args.image_dir is None:
        args.image_dir = ROOT / "sample_images"
    if args.out is None:
        args.out = ROOT / "outputs" / datetime.now().strftime("specialist-%Y%m%d-%H%M%S-%f")
    args.out = args.out.resolve()
    try:
        images = resolve_images(args.images, args.image_dir)
        validate_stems(images)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for image in images:
        if not image.is_file():
            parser.error(f"Missing input image: {image}")
    for path in (args.tatr_python, args.ocr_python):
        if not path.is_file():
            parser.error(f"Missing Python environment: {path}. See scripts/setup.ps1")
    if args.directml_dir and not args.directml_dir.is_dir():
        parser.error(f"Missing DirectML directory: {args.directml_dir}")
    weights = [args.model_dir / name for name in ("config.json", "preprocessor_config.json", "model.safetensors")]
    weights += [ROOT / "models/ocr-v6" / f"PP-OCRv6_{task}_{size}.onnx"
                for size in ("small", "medium") for task in ("det", "rec")]
    missing = [str(path) for path in weights if not path.is_file()]
    if missing:
        parser.error("Missing weights (see docs/table-specialist/method.md):\n" + "\n".join(missing))
    return args


def main(argv=None):
    args = parse_args(argv)
    base = args.out / "base"
    source = ["--images", *args.images] if args.images else ["--image-dir", args.image_dir]
    runtime = [args.tatr_python, "-B", "-X", "utf8", "-u"]
    common = ["--ocr-python", args.ocr_python, "--workers", str(args.workers)]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    print(f"[1/2] TATR + PP-OCRv6 Small -> {base}", flush=True)
    first = subprocess.run([*runtime, ROOT / "run_enhanced_table.py", *source, "--out", base,
                            "--model-dir", args.model_dir, "--threads", str(args.threads), *common], env=env)
    if first.returncode:
        return first.returncode

    print("[2/2] PP-OCRv6 Medium + glyph correction + final assignment", flush=True)
    extra = ["--directml-dir", args.directml_dir] if args.directml_dir else []
    second = subprocess.run([*runtime, ROOT / "run_specialist.py", "--base", base, "--out", args.out,
                             *common, *extra], env=env)
    if not second.returncode:
        print(f"Final HTML, CSV, PNG: {args.out / 'tables'}\nFinal JSON: {args.out / 'result'}")
    return second.returncode


if __name__ == "__main__":
    sys.exit(main())
