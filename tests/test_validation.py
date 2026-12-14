import io
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_benchmark as runner


class ValidationTests(unittest.TestCase):
    def test_study_rejects_nested_results_before_starting_long_inference(self):
        with TemporaryDirectory() as tmp, patch.object(runner, "study") as study, \
                patch("sys.argv", ["run_benchmark.py", "study", "--out", tmp, "--results", str(Path(tmp) / "ocr")]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main()
            study.assert_not_called()

    def test_missing_ablation_input_does_not_create_an_empty_cache(self):
        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "not-a-benchmark"
            with patch("sys.argv", ["run_benchmark.py", "ablate", "--out", str(missing)]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.main()
            self.assertFalse(missing.exists())

    def test_benchmark_runner_can_dispatch_ablation_without_reinference(self):
        import os
        import subprocess
        if os.name != "nt":
            self.skipTest("Windows launcher")
        with TemporaryDirectory() as tmp:
            # A matching interpreter is needed for the machine-local batch file.
            if not ((runner.ROOT / ".venv-tatr/Scripts/python.exe").exists() or
                    list(runner.ROOT.parent.glob("PubTables-1M*/.venv-download/Scripts/python.exe"))):
                self.skipTest("No launcher environment")
            folder = Path(tmp)
            marker = folder / "invalid-input"
            proc = subprocess.run([str(runner.ROOT / "run_benchmark.bat"), "ablate", "--out", str(marker)],
                                  cwd=runner.ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("manifest.json", proc.stderr)
            self.assertFalse(marker.exists())

    def test_prepare_reads_only_selected_validation_images_from_tar(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            args = SimpleNamespace(data=root, out=out, count=1, seed=42, split="val")
            prefix = "PubTables-1M-Structure_"
            for folder in ("Filelists", "Images_Val", "Annotations_Val"):
                (root / (prefix + folder)).mkdir()
            # Official population size, lightweight XML/JPEG fixtures.
            ids = [f"PMC{i:06}_table_0" for i in range(94959)]
            (root / (prefix + "Filelists/val_filelist.txt")).write_text(
                "".join(f"val/{name}.xml\n" for name in ids), encoding="utf-8")
            name = "PMC083810_table_0"
            (root / (prefix + f"Annotations_Val/{name}.xml")).write_bytes(b"<annotation/>")
            archive = root / (prefix + "Images_Val") / (prefix + "Images_Val.tar")
            with tarfile.open(archive, "w") as tar:
                for key in [name, ids[0]]:
                    entry = tarfile.TarInfo(f"images/{key}.jpg")
                    entry.size = 3
                    tar.addfile(entry, io.BytesIO(b"jpg"))
            runner.prepare(args)
            data = runner.verify_manifest(out)
            self.assertEqual((data["split"], data["population"]), ("val", 94959))
            self.assertEqual([s["id"] for s in data["samples"]], [name])
            self.assertEqual([p.name for p in out.rglob("*.jpg")], [name + ".jpg"])
            image = Path(data["samples"][0]["image"])
            self.assertEqual(image.read_bytes(), b"jpg")
            image.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                runner.prepare(args)
            self.assertEqual(image.read_bytes(), b"bad")

    def test_rejects_different_split_before_writing_inside_existing_cache(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            runner.write_json(out / "manifest.json", {"split": "test"})
            args = SimpleNamespace(data=out, out=out, count=1, seed=42, split="val")
            with self.assertRaisesRegex(ValueError, "split"):
                runner.prepare(args)
            self.assertEqual(len(list(out.iterdir())), 1)

    def test_study_cli_selects_validation_and_preserves_original_output(self):
        with TemporaryDirectory() as tmp, patch.object(runner, "ROOT", Path(tmp)), \
                patch.object(runner, "study") as study, \
                patch("sys.argv", ["run_benchmark.py", "study", "--count", "9"]):
            runner.main()
            args = study.call_args.args[0]
            self.assertEqual((args.split, args.count), ("val", 9))
            self.assertTrue(args.out.parent.samefile(Path(tmp) / "outputs"))
            self.assertNotEqual(args.out, runner.DEFAULT_OUT)
            self.assertTrue(args.current_only)
