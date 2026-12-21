"""Exercise the launcher without loading torch, OCR models or reference data."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import specialist_cli


class SpecialistLauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "表格 项目"
        self.root.mkdir()
        for script in ("run_specialist.bat", "specialist_cli.py", "tatr_ocr/inputs.py", "tatr_ocr/__init__.py"):
            dest = self.root / script
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(specialist_cli.ROOT / script, dest)
        for stage in ("run_enhanced_table.py", "run_specialist.py"):
            (self.root / stage).write_text(
                "import json, os, pathlib, sys\n"
                "p = pathlib.Path(__file__)\n"
                "p.with_suffix('.json').write_text(json.dumps(sys.argv[1:]), encoding='utf8')\n"
                "sys.exit(int(os.environ.get(p.stem, '0')))\n", encoding="utf8")
        self.image = self.root / "sample_images/示例 09.jpg"
        self.image.parent.mkdir()
        self.image.touch()
        tatr = self.root / "models/table-transformer-structure-recognition"
        tatr.mkdir(parents=True)
        for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
            (tatr / name).touch()
        ocr = self.root / "models/ocr-v6"
        ocr.mkdir()
        for size in ("small", "medium"):
            for task in ("det", "rec"):
                (ocr / f"PP-OCRv6_{task}_{size}.onnx").touch()
        self.env = dict(os.environ, TATR_PYTHON=sys.executable, PYTHONIOENCODING="utf-8")

    def launch(self, *args, code=0):
        if os.name == "nt":
            cmd = [self.root / "run_specialist.bat"]
        else:
            cmd = [sys.executable, self.root / "specialist_cli.py"]
        result = subprocess.run([*cmd, *args], env=self.env, cwd=self.root.parent,
                                text=True, capture_output=True, encoding="utf8", timeout=30)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result

    def args(self, name):
        return json.loads((self.root / (name + ".json")).read_text(encoding="utf8"))

    def test_default_batch_uses_bundled_samples_and_fresh_directory(self):
        self.launch("--ocr-python", sys.executable)
        first, second = self.args("run_enhanced_table"), self.args("run_specialist")
        self.assertTrue(Path(first[first.index("--image-dir")+1]).samefile(self.image.parent))
        out = Path(second[second.index("--out")+1])
        self.assertEqual(Path(first[first.index("--out")+1]), out / "base")
        self.assertEqual(Path(second[second.index("--base")+1]), out / "base")
        self.assertNotIn("--directml-dir", second)
        self.launch("--ocr-python", sys.executable)
        self.assertNotEqual(second, self.args("run_specialist"))

    def test_relative_inputs_local_settings_and_stage_options(self):
        settings = {"ocr_python": sys.executable, "directml_dir": "models"}
        (self.root / "run_specialist.local.json").write_text(json.dumps(settings), encoding="utf8")
        image = self.image.relative_to(self.root.parent)
        other = self.image.with_name("表 2.jpg")
        result = self.launch("--images", image, other, code=2)
        self.assertIn("Missing input image", result.stderr)
        self.assertFalse((self.root / "run_enhanced_table.json").exists())
        other.touch()
        self.launch("--images", image, other, "--out", "结果 目录", "--workers", "2", "--threads", "3")
        first, second = self.args("run_enhanced_table"), self.args("run_specialist")
        self.assertEqual(first[first.index("--images")+1:first.index("--out")], [str(image), str(other)])
        self.assertEqual(first[first.index("--threads")+1], "3")
        self.assertNotIn("--threads", second)
        self.assertNotIn("--directml-dir", first)
        self.assertTrue(Path(second[second.index("--directml-dir")+1]).samefile(self.root / "models"))
        self.assertEqual(Path(second[second.index("--out")+1]), self.root.parent.resolve() / "结果 目录")
        for argv in (first, second):
            self.assertEqual(argv[argv.index("--workers")+1], "2")

    def test_stop_on_stage_failure_and_propagate_exit_status(self):
        for name, status in (("run_enhanced_table", 7), ("run_specialist", 8)):
            self.env[name] = str(status)
            result = self.launch("--image-dir", self.image.parent, "--ocr-python", sys.executable, code=status)
            self.assertNotIn("Final HTML", result.stdout)
            if name == "run_enhanced_table":
                self.assertFalse((self.root / "run_specialist.json").exists())
            del self.env[name]

    def test_missing_medium_weights_fail_before_first_model(self):
        (self.root / "models/ocr-v6/PP-OCRv6_det_medium.onnx").unlink()
        result = self.launch("--ocr-python", sys.executable, code=2)
        self.assertIn("PP-OCRv6_det_medium.onnx", result.stderr)
        self.assertFalse((self.root / "run_enhanced_table.json").exists())
