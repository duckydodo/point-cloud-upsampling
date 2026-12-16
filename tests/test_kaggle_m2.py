"""Unit tests for Milestone 2: Kaggle container constraints, recursive discovery, and disk safety."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from kaggle_runners.kaggle_utils import (
    checkpoint_mirror,
    get_directory_size_mb,
    list_kaggle_inputs,
    locate_stage1_artifacts,
    locate_stage2_artifacts,
    log_disk_usage,
)
from pcseg import settings

try:
    import torch
    from pcseg.pu_core import safe_torch_load
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestKaggleMilestone2(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_m2_")
        self.temp_path = Path(self.temp_dir)
        self.mock_workspace = self.temp_path / "workspace"
        self.mock_workspace.mkdir(parents=True, exist_ok=True)

        self.orig_root = os.environ.get("PCSEG_ROOT")
        self.orig_data = os.environ.get("PCSEG_DATA")
        os.environ.pop("PCSEG_DATA", None)
        os.environ["PCSEG_ROOT"] = str(self.mock_workspace)
        settings.refresh_paths()

    def tearDown(self):
        if self.orig_root:
            os.environ["PCSEG_ROOT"] = self.orig_root
        else:
            os.environ.pop("PCSEG_ROOT", None)
        if self.orig_data:
            os.environ["PCSEG_DATA"] = self.orig_data
        else:
            os.environ.pop("PCSEG_DATA", None)
        settings.refresh_paths()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_settings_refresh_paths(self):
        """Test that settings.refresh_paths dynamically updates all derived Path attributes."""
        new_dir = self.temp_path / "dynamic_workspace"
        os.environ["PCSEG_ROOT"] = str(new_dir)
        settings.refresh_paths()
        self.assertEqual(settings.ROOT, new_dir.resolve())
        self.assertEqual(settings.DATA, (new_dir / "data").resolve())
        self.assertEqual(settings.EXP, (new_dir / "exp").resolve())
        self.assertEqual(settings.UPSAMPLER, (new_dir / "upsampler").resolve())
        self.assertEqual(settings.RESULTS, (new_dir / "results").resolve())

    def test_safe_shm_workers(self):
        """Test safe_shm_workers capping logic."""
        # When requesting 8 workers, should return integer <= 8
        w = settings.safe_shm_workers(8)
        self.assertIsInstance(w, int)
        self.assertGreaterEqual(w, 0)
        self.assertLessEqual(w, 8)

        # In Kaggle environment, caps at <= 2
        os.environ["KAGGLE_KERNEL_RUN_TYPE"] = "Interactive"
        try:
            w_kaggle = settings.safe_shm_workers(8)
            self.assertLessEqual(w_kaggle, 2)
        finally:
            os.environ.pop("KAGGLE_KERNEL_RUN_TYPE", None)

    def test_checkpoint_mirror_filters_bulky_checkpoints(self):
        """Test checkpoint_mirror copies model_best/last.pth but excludes bulky epoch_*.pth."""
        exp_name = "test_exp"
        exp_src = settings.EXP / exp_name
        model_dir = exp_src / "model"
        model_dir.mkdir(parents=True, exist_ok=True)

        # Create dummy weights
        (model_dir / "model_best.pth").write_text("best")
        (model_dir / "model_last.pth").write_text("last")
        (model_dir / "epoch_10.pth").write_text("epoch10")
        (model_dir / "epoch_20.pth").write_text("epoch20")
        (exp_src / "config.py").write_text("# config")
        (exp_src / "train.log").write_text("log")

        out_dir = self.temp_path / "kaggle_working"
        checkpoint_mirror(exp_name, out_dir)

        dst_model = out_dir / "exp" / exp_name / "model"
        self.assertTrue((dst_model / "model_best.pth").exists())
        self.assertTrue((dst_model / "model_last.pth").exists())
        # Bulk epoch weights MUST be excluded
        self.assertFalse((dst_model / "epoch_10.pth").exists())
        self.assertFalse((dst_model / "epoch_20.pth").exists())

        self.assertTrue((out_dir / "exp" / exp_name / "config.py").exists())
        self.assertTrue((out_dir / "exp" / exp_name / "train.log").exists())

    def test_recursive_stage1_artifact_discovery(self):
        """Test locate_stage1_artifacts recursively finds best.pt and split_indices_sparse25.npz."""
        nested_stage1 = self.temp_path / "deep" / "nested" / "stage1_run"
        nested_ups = nested_stage1 / "upsampler" / "full_x4"
        nested_ups.mkdir(parents=True, exist_ok=True)
        (nested_ups / "best.pt").write_text("mock_best_pt")
        (nested_ups / "last.pt").write_text("mock_last_pt")
        (nested_stage1 / "split_indices_sparse25.npz").write_text("mock_npz")

        stage1_dir, found_indices = locate_stage1_artifacts(stage1_input_dir=str(self.temp_path / "deep"))
        self.assertIsNotNone(stage1_dir)
        self.assertIsNotNone(found_indices)
        self.assertTrue(found_indices.exists())
        self.assertTrue((settings.UPSAMPLER / "full_x4" / "best.pt").exists())
        self.assertTrue((settings.UPSAMPLER / "full_x4" / "last.pt").exists())

    def test_recursive_stage2_artifact_discovery(self):
        """Test locate_stage2_artifacts recursively finds baseline results and checkpoints."""
        nested_stage2 = self.temp_path / "deep" / "nested" / "stage2_run"
        res_dir = nested_stage2 / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "A_dense_on_dense.json").write_text(json.dumps({"mIoU": 0.5}))
        (res_dir / "B_sparse25_on_sparse25.json").write_text(json.dumps({"mIoU": 0.45}))

        exp_model = nested_stage2 / "exp" / "A_dense" / "model"
        exp_model.mkdir(parents=True, exist_ok=True)
        (exp_model / "model_best.pth").write_text("mock_weight")

        stage2_dir = locate_stage2_artifacts(stage2_input_dir=str(self.temp_path / "deep"))
        self.assertIsNotNone(stage2_dir)
        self.assertTrue((settings.RESULTS / "A_dense_on_dense.json").exists())
        self.assertTrue((settings.RESULTS / "B_sparse25_on_sparse25.json").exists())
        self.assertTrue((settings.EXP / "A_dense" / "model" / "model_best.pth").exists())

    def test_fail_fast_on_missing_artifacts(self):
        """Test locate_stage1_artifacts and locate_stage2_artifacts fail fast when required inputs are missing."""
        empty_dir = self.temp_path / "empty_input"
        empty_dir.mkdir(parents=True, exist_ok=True)

        with self.assertRaises(RuntimeError) as ctx1:
            locate_stage1_artifacts(stage1_input_dir=str(empty_dir), smoke_test=False)
        self.assertIn("ERROR: Stage 1 artifacts not found!", str(ctx1.exception))

        with self.assertRaises(RuntimeError) as ctx2:
            locate_stage2_artifacts(stage2_input_dir=str(empty_dir), smoke_test=False)
        self.assertIn("ERROR: Stage 2 artifacts not found!", str(ctx2.exception))

    def test_patch_pointcept_idempotent_with_numpy_and_torch_guards(self):
        """Test patch_pointcept injects RandomSparsify, SphereCrop, torch.load, and NumPy 2.x guards idempotently."""
        import numpy as np
        from pcseg.compat import patch_pointcept

        pdir = self.temp_path / "Pointcept"
        (pdir / "pointcept" / "datasets").mkdir(parents=True)
        transform_py = pdir / "pointcept" / "datasets" / "transform.py"
        init_py = pdir / "pointcept" / "__init__.py"
        transform_py.write_text("# base transforms\n")
        init_py.write_text("# pointcept init\n")

        self.assertTrue(patch_pointcept(pdir))
        self.assertFalse(patch_pointcept(pdir))

        t_text = transform_py.read_text()
        i_text = init_py.read_text()
        self.assertEqual(t_text.count("class RandomSparsify"), 1)
        self.assertEqual(t_text.count('name="SphereCrop", force=True'), 1)
        self.assertEqual(i_text.count("def _safe_torch_load"), 1)
        self.assertEqual(i_text.count("pcseg patch: PyTorch 2.6+"), 1)
        self.assertEqual(i_text.count("pcseg patch: NumPy 2.x"), 1)

        # Verify NumPy 2.x removed aliases are safely available after importing pcseg.compat
        for alias in ("float", "int", "bool", "object", "NaN", "Inf"):
            self.assertIn(alias, np.__dict__)

    def test_pointcept_python_override_in_env_and_run(self):
        """Test PCSEG_POINTCEPT_PYTHON routes Pointcept train_cmd/test_cmd to isolated interpreter."""
        from pcseg import env_setup, run

        orig_py = os.environ.get("PCSEG_POINTCEPT_PYTHON")
        fake_py = "/tmp/pt_env/bin/python"
        try:
            os.environ["PCSEG_POINTCEPT_PYTHON"] = fake_py
            self.assertEqual(env_setup.pointcept_python(), fake_py)
            t_cmd = run.train_cmd("A_dense", self.temp_path / "cfg.py", exp=self.mock_workspace / "exp")
            self.assertEqual(t_cmd[0], fake_py)
            eval_cmd, _ = run.test_cmd(
                "A_dense", "dense", self.temp_path / "cfg.py",
                self.temp_path / "w.pth", self.temp_path / "data",
                exp=self.mock_workspace / "exp",
            )
            self.assertEqual(eval_cmd[0], fake_py)
        finally:
            if orig_py is None:
                os.environ.pop("PCSEG_POINTCEPT_PYTHON", None)
            else:
                os.environ["PCSEG_POINTCEPT_PYTHON"] = orig_py

    def test_rejects_fake_mamba_and_prefers_uv(self):
        """Test _is_valid_conda_manager rejects BDD mamba and _find_env_manager selects uv."""
        from unittest import mock
        from kaggle_runners import kaggle_utils

        fake_bin = self.temp_path / "bin"
        fake_bin.mkdir(parents=True, exist_ok=True)

        # Fake BDD test runner `mamba` (exits 2 on `create --help`)
        fake_mamba = fake_bin / "mamba"
        fake_mamba.write_text("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo '0.11.2'; exit 0; fi\necho 'unrecognized arguments' >&2\nexit 2\n")
        fake_mamba.chmod(0o755)
        self.assertFalse(kaggle_utils._is_valid_conda_manager(str(fake_mamba)))

        # Valid conda-like binary
        good_conda = fake_bin / "conda"
        good_conda.write_text("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'conda 24.9.2'; exit 0; fi\nif [ \"$1\" = \"create\" ]; then echo 'usage: conda create --prefix PATH'; exit 0; fi\nexit 1\n")
        good_conda.chmod(0o755)
        self.assertTrue(kaggle_utils._is_valid_conda_manager(str(good_conda)))

        # Valid `uv` binary
        fake_uv = fake_bin / "uv"
        fake_uv.write_text("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'uv 0.6.0'; exit 0; fi\nexit 0\n")
        fake_uv.chmod(0o755)

        orig_path = os.environ.get("PATH", "")
        os.environ["PATH"] = str(fake_bin)
        try:
            kind, cmd = kaggle_utils._find_env_manager(allow_install_uv=False)
            self.assertEqual(kind, "uv")
            self.assertEqual(cmd, [str(fake_uv)])

            # Removing uv still rejects fake_mamba and falls back to validated good_conda
            fake_uv.unlink()
            orig_which = shutil.which
            with mock.patch("kaggle_runners.kaggle_utils._resolve_uv_cmd", return_value=None):
                kind2, cmd2 = kaggle_utils._find_env_manager(allow_install_uv=False)
                self.assertEqual(kind2, "conda")
                self.assertEqual(cmd2, [str(good_conda)])

                # Removing good_conda leaves only fake_mamba -> rejected, returns (None, None)
                good_conda.unlink()
                self.assertFalse(kaggle_utils._is_valid_conda_manager(str(fake_mamba)))
                orig_exists = Path.exists
                def _no_opt_conda(p):
                    if str(p).startswith("/opt/conda"):
                        return False
                    return orig_exists(p)
                with mock.patch.object(Path, "exists", _no_opt_conda):
                    kind3, cmd3 = kaggle_utils._find_env_manager(allow_install_uv=False)
                    self.assertIsNone(kind3)
                    self.assertIsNone(cmd3)
        finally:
            os.environ["PATH"] = orig_path

    def test_py313_skips_host_spconv_wheels(self):
        """Test setup_kaggle_env skips host spconv wheels on Python >= 3.13 and calls _provision_pt_env_py311."""
        from collections import namedtuple
        from unittest import mock
        from kaggle_runners import kaggle_utils

        VersionInfo = namedtuple("VersionInfo", "major minor micro releaselevel serial")
        orig_pt_py = os.environ.get("PCSEG_POINTCEPT_PYTHON")
        try:
            with mock.patch("kaggle_runners.kaggle_utils.settings.gpu_info", return_value=("Tesla T4", 15.0, "7.5")), \
                 mock.patch("kaggle_runners.kaggle_utils._test_cuda_spconv", return_value=False), \
                 mock.patch("kaggle_runners.kaggle_utils._run_checked_cmd") as mock_cmd, \
                 mock.patch("kaggle_runners.kaggle_utils._provision_pt_env_py311", return_value="/tmp/pt_env/bin/python") as mock_prov, \
                 mock.patch.object(kaggle_utils.sys, "version_info", VersionInfo(3, 13, 16, "final", 0)):
                kaggle_utils.setup_kaggle_env(install_spconv=True, setup_pointcept=False)
                mock_cmd.assert_not_called()
                mock_prov.assert_called_once_with("/tmp/pt_env")
                self.assertEqual(os.environ.get("PCSEG_POINTCEPT_PYTHON"), "/tmp/pt_env/bin/python")
        finally:
            if orig_pt_py is None:
                os.environ.pop("PCSEG_POINTCEPT_PYTHON", None)
            else:
                os.environ["PCSEG_POINTCEPT_PYTHON"] = orig_pt_py

    def test_wandb_disabled_and_import_test_called(self):
        """Test pointcept_env disables wandb and setup_kaggle_env runs import_test when setup_pointcept=True."""
        from unittest import mock
        from kaggle_runners import kaggle_utils
        from pcseg import env_setup

        orig_wandb_mode = os.environ.get("WANDB_MODE")
        orig_wandb_silent = os.environ.get("WANDB_SILENT")
        try:
            with mock.patch("kaggle_runners.kaggle_utils.settings.gpu_info", return_value=None), \
                 mock.patch("pcseg.env_setup.prepare_pointcept") as mock_prep, \
                 mock.patch("pcseg.env_setup.import_test") as mock_imp:
                kaggle_utils.setup_kaggle_env(install_spconv=False, setup_pointcept=True)
                mock_prep.assert_called_once()
                mock_imp.assert_called_once()

            env = env_setup.pointcept_env()
            self.assertEqual(env.get("WANDB_MODE"), "disabled")
            self.assertEqual(env.get("WANDB_SILENT"), "true")
        finally:
            if orig_wandb_mode is None:
                os.environ.pop("WANDB_MODE", None)
            else:
                os.environ["WANDB_MODE"] = orig_wandb_mode
            if orig_wandb_silent is None:
                os.environ.pop("WANDB_SILENT", None)
            else:
                os.environ["WANDB_SILENT"] = orig_wandb_silent

    def test_existing_pt_env_syncs_complete_deps(self):
        """Test _provision_pt_env_py311 runs uv pip install with wandb/h5py/Pillow/packaging/regex even if pt_env exists."""
        from types import SimpleNamespace
        from unittest import mock
        from kaggle_runners import kaggle_utils

        fake_env = self.temp_path / "pt_env"
        fake_py = fake_env / "bin" / "python"
        fake_py.parent.mkdir(parents=True, exist_ok=True)
        fake_py.write_text("#!/bin/sh\nexit 0\n")

        with mock.patch("kaggle_runners.kaggle_utils._resolve_uv_cmd", return_value=["/usr/bin/uv"]), \
             mock.patch("kaggle_runners.kaggle_utils._run_checked_cmd", return_value=SimpleNamespace(returncode=0)) as mock_cmd, \
             mock.patch("kaggle_runners.kaggle_utils._test_cuda_spconv", return_value=True):
            res = kaggle_utils._provision_pt_env_py311(str(fake_env))
            self.assertEqual(res, str(fake_py))
            mock_cmd.assert_called_once()
            cmd_args = mock_cmd.call_args[0][0]
            self.assertEqual(cmd_args[:4], ["/usr/bin/uv", "pip", "install", "--python"])
            for pkg in ("wandb", "h5py", "Pillow", "packaging", "regex", "spconv-cu124", "numpy<2"):
                self.assertIn(pkg, cmd_args)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for upsample_scene regression test")
    def test_upsample_scene_small_cloud_below_patch_size(self):
        """Test upsample_scene does not raise IndexError when N < patch_size (e.g. N=100 < 256)."""
        import numpy as np
        from pcseg.pu_core import PUNet
        from pcseg.pu_data import interp_scene, upsample_scene

        rng = np.random.default_rng(0)
        coord = rng.uniform(0.0, 3.0, size=(100, 3)).astype(np.float32)
        color = rng.integers(0, 256, size=(100, 3)).astype(np.float32)

        model = PUNet(up_ratio=4, k=8, width=16).to("cpu")
        up_coord, up_color, stats = upsample_scene(
            model, coord, color, up_ratio=4, n_in=256, batch=4, device="cpu", verbose=False
        )
        self.assertEqual(up_coord.ndim, 2)
        self.assertEqual(up_coord.shape[1], 3)
        self.assertEqual(up_color.shape, up_coord.shape)
        self.assertLessEqual(stats["coverage"], 1.0)
        self.assertGreater(len(up_coord), 0)

        # Also check interp_scene when N < up_ratio
        ic, irgb = interp_scene(coord[:2], color[:2], up_ratio=4)
        self.assertEqual(ic.shape, (8, 3))
        self.assertEqual(irgb.shape, (8, 3))


if __name__ == "__main__":
    unittest.main()
