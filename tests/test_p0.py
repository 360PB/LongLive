"""P0 smoke tests for LongLive 2.0 deployment.

These tests verify the most critical paths without requiring a GPU,
network access, or actual model weights.

Heavy imports are run in isolated subprocesses so the test runner itself
stays lightweight and does not accumulate GPU/Gradio/Torch memory.

Run with:
    python -m unittest tests.test_p0 -v
"""

import importlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def _run_py(code: str, extra_env: dict | None = None, timeout: int = 90) -> subprocess.CompletedProcess:
    """Run Python code in a subprocess from the repo root."""
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [PYTHON, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )


class TestImports(unittest.TestCase):
    """Lightweight modules can be imported without side effects."""

    def test_download_script_import(self):
        proc = _run_py("import download_models; assert callable(download_models.main)")
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_gradio_app_import(self):
        proc = _run_py(
            "import longlive2_gradio_app; "
            "assert callable(longlive2_gradio_app._build_config); "
            "assert callable(longlive2_gradio_app._load_base_config)"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skip("Heavy torch/pipeline import; run manually when GPU memory is available")
    def test_inference_imports(self):
        for module in ("inference", "inference_sp"):
            with self.subTest(module=module):
                proc = _run_py(f"import {module}; assert callable({module}.main)")
                self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skip("Heavy torch/pipeline import; run manually when GPU memory is available")
    def test_train_import(self):
        proc = _run_py("import train; assert callable(train.main)")
        self.assertEqual(proc.returncode, 0, proc.stderr)


class TestMainGuards(unittest.TestCase):
    """Top-level scripts must not execute code on import."""

    _GUARDED_SCRIPTS = [
        "download_models.py",
        "download_models_v8.py",
        "inference.py",
        "inference_sp.py",
        "train.py",
    ]

    def test_all_top_level_scripts_have_main_guard(self):
        for name in self._GUARDED_SCRIPTS:
            path = REPO_ROOT / name
            with self.subTest(script=name):
                self.assertTrue(path.exists(), f"{name} missing")
                text = path.read_text(encoding="utf-8")
                self.assertIn('if __name__ == "__main__":', text)


class TestModelPaths(unittest.TestCase):
    """AutoDL model paths must be aligned across scripts."""

    def test_gradio_autodl_paths_use_longlive_subdir(self):
        source = (REPO_ROOT / "longlive2_gradio_app.py").read_text(encoding="utf-8")
        self.assertIn('"/root/autodl-tmp/wan_models/Wan2.2-TI2V-5B"', source)
        self.assertIn(
            '"/root/autodl-tmp/longlive_weights/LongLive-2.0-5B/nvfp4_quantized"',
            source,
        )
        self.assertIn(
            '"/root/autodl-tmp/longlive_weights/LongLive-2.0-5B/lora_weights/2step"',
            source,
        )

    def test_gradio_defaults_to_vertical_resolution(self):
        source = (REPO_ROOT / "longlive2_gradio_app.py").read_text(encoding="utf-8")
        # 宽度默认 720，高度默认 1280，即竖屏 720x1280
        self.assertIn('"default_resolution": [720, 1280]', source)
        self.assertIn('width = gr.Slider(640, 1280, value=720, step=16, label="宽度")', source)
        self.assertIn('height = gr.Slider(360, 1280, value=1280, step=32, label="高度")', source)

    def test_download_script_uses_autodl_root(self):
        source = (REPO_ROOT / "download_models.py").read_text(encoding="utf-8")
        self.assertIn('BASE_DIR = Path("/root/autodl-tmp")', source)
        self.assertIn('WAN_MODEL_DIR = BASE_DIR / "wan_models" / "Wan2.2-TI2V-5B"', source)
        self.assertIn(
            'LONG_LIVE_DIR = BASE_DIR / "longlive_weights" / "LongLive-2.0-5B"', source
        )


class TestDownloadScript(unittest.TestCase):
    """download_models.py base-dir selection and failure handling."""

    def test_main_creates_expected_dirs_under_env_override(self):
        tmp = tempfile.mkdtemp()
        code = f"""
import os, tempfile, download_models, shutil
tmp = {tmp!r}
os.environ['LONGLIVE_MODEL_DIR'] = tmp
download_models.download_repo = lambda repo_id, dest_dir, repo_name: True
download_models.main()
assert (download_models.Path(tmp) / 'wan_models' / 'Wan2.2-TI2V-5B').exists()
assert (download_models.Path(tmp) / 'longlive_weights' / 'LongLive-2.0-5B').exists()
"""
        try:
            proc = _run_py(code, extra_env={"LONGLIVE_MODEL_DIR": tmp})
            self.assertEqual(proc.returncode, 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_main_exits_nonzero_on_download_failure(self):
        code = """
import os, tempfile, download_models, shutil
tmp = tempfile.mkdtemp()
os.environ['LONGLIVE_MODEL_DIR'] = tmp
download_models.download_repo = lambda repo_id, dest_dir, repo_name: (
    repo_id != "Wan-AI/Wan2.2-TI2V-5B"
)
try:
    download_models.main()
finally:
    shutil.rmtree(tmp, ignore_errors=True)
"""
        proc = _run_py(code)
        self.assertEqual(
            proc.returncode,
            1,
            f"Expected exit code 1, got {proc.returncode}. stdout: {proc.stdout}",
        )


class TestGradioConfig(unittest.TestCase):
    """Gradio temporary YAML and data-directory generation."""

    def test_build_config_generates_valid_config(self):
        code = """
import json, os, tempfile, shutil
import longlive2_gradio_app as app
out = app.Path(app.CONFIG['output_dir']) / 'test.mp4'
cfg_path, temp_dir = app._build_config(
    prompt='a cat playing piano',
    output_path=str(out),
    width=1280,
    height=720,
    num_frames=32,
    steps=2,
    seed=42,
    mode='t2v',
)
cfg = app.OmegaConf.load(cfg_path)
result = {
    'cfg_path': str(cfg_path),
    'temp_dir': str(temp_dir),
    'image_or_video_shape': list(cfg.image_or_video_shape),
    'sampling_steps': int(cfg.inference.sampling_steps),
    'seed': int(cfg.logging.seed),
    'data_path_exists': app.Path(cfg.data.data_path).exists(),
}
print(json.dumps(result))
# do NOT remove temp_dir here; parent will clean it up
"""
        proc = _run_py(code)
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        try:
            self.assertTrue(Path(result["cfg_path"]).exists())
            self.assertTrue(Path(result["temp_dir"]).exists())
            self.assertTrue(result["data_path_exists"])
            # latent shape sanity check: 1280x720 / 16, 32 / 4
            self.assertEqual(result["image_or_video_shape"], [1, 8, 48, 45, 80])
            self.assertEqual(result["sampling_steps"], 2)
            self.assertEqual(result["seed"], 42)
        finally:
            import shutil
            shutil.rmtree(result["temp_dir"], ignore_errors=True)


class TestStartupScripts(unittest.TestCase):
    """Shell / batch launchers must exist, be valid, and detect missing models."""

    def test_linux_scripts_pass_syntax_check(self):
        for name in ["start_webui.sh", "download_models_run.sh"]:
            path = REPO_ROOT / name
            with self.subTest(script=name):
                self.assertTrue(path.exists(), f"{name} missing")
                result = subprocess.run(
                    ["bash", "-n", str(path)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_start_webui_sh_contains_model_detection(self):
        source = (REPO_ROOT / "start_webui.sh").read_text(encoding="utf-8")
        self.assertIn("_dir_has_files", source)
        self.assertIn("download_models_run.sh", source)
        self.assertIn("wan_models/Wan2.2-TI2V-5B", source)
        self.assertIn("longlive_weights/LongLive-2.0-5B", source)

    def test_start_webui_bat_contains_model_detection(self):
        source = (REPO_ROOT / "start_webui.bat").read_text(encoding="utf-8")
        self.assertIn("WAN_MODEL_DIR", source)
        self.assertIn("LONG_LIVE_DIR", source)
        self.assertIn("download_models_run.bat", source)
        self.assertIn("NO_PAUSE", source)


if __name__ == "__main__":
    unittest.main()
