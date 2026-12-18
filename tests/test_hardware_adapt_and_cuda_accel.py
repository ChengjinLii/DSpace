"""Unit tests for hardware-adaptive scaling, OOM fallback, Windows cache locks, and CPU/CUDA kernels."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from shared.hardware_adapt import (
    GIB,
    MIB,
    adaptive_cpu_slab_z,
    adaptive_cuda_batch_size,
    adaptive_cuda_scaled_batch,
    is_cuda_oom,
    optimal_cpu_torch_threads,
    run_cuda_chunked_with_oom_fallback,
)
from scripts.run_batch_pipeline import build_parser as build_batch_parser

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_DIPY = importlib.util.find_spec("dipy") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None


class HardwareAdaptUnitTests(unittest.TestCase):
    def test_noddi_caps_automatic_concurrency_without_changing_explicit_settings(self):
        from microstructure.noddi_accel import _resolve_noddi_cpu_workers as workers

        with patch.dict(os.environ, {"SLICERDSPACE_STAGE_CPUS": ""}), patch("sys.platform", "linux"), \
             patch("shared.hardware_adapt.query_host_available_ram_bytes", return_value=8 * GIB) as ram, \
             patch("shared.numeric_threads.available_cpu_count", return_value=2):
            self.assertEqual(workers(8, auto_nthreads=True, n_vox=1000, n_dirs=50), (2, False))
            ram.return_value = 0
            self.assertEqual(workers(8, auto_nthreads=True, n_vox=1000, n_dirs=50), (1, False))
            self.assertEqual(workers(4, auto_nthreads=False, n_vox=1000, n_dirs=50), (4, False))

    def test_zero_headroom_does_not_restore_full_parallelism(self):
        from shared import hardware_adapt as hw
        from preprocessing import dipy_accel as da

        with patch.object(hw, "query_host_available_ram_bytes", return_value=0):
            for platform in ("win32", "darwin", "linux"):
                self.assertEqual(hw.adaptive_spawn_workers(16, platform_name=platform, total_ram_gib=128), 1)
        self.assertEqual(da._low_ram_worker_cap(0), 1)
        self.assertEqual(da._mppca_cpu_batch_bytes(0), 32 * MIB)
        with patch.object(hw, "query_cuda_free_total_bytes", return_value=(0, 24 * GIB)):
            for choose in (hw.adaptive_cuda_batch_size, hw.adaptive_cuda_scaled_batch):
                self.assertEqual(choose(MIB, 128, min_batch=1), 1)
        with patch.object(hw, "query_cuda_free_total_bytes", return_value=(16 * GIB, 24 * GIB)):
            self.assertEqual(hw.adaptive_cuda_batch_size(GIB, 128, min_batch=1, safety_fraction=.25), 4)
        with patch.object(hw, "query_gpu_free_total_bytes", return_value=(0, 24 * GIB)):
            self.assertEqual(hw.adaptive_gpu_scaled_batch(MIB, 128, min_batch=1), 1)

    def test_mps_is_bounded_by_shared_host_memory_and_allocator(self):
        import sys
        from types import SimpleNamespace
        from shared import hardware_adapt as hw

        mps = SimpleNamespace(recommended_max_memory=lambda: 24 * GIB, driver_allocated_memory=lambda: GIB)
        with patch.dict(sys.modules, {"torch": SimpleNamespace(mps=mps)}), \
             patch.object(hw, "is_mps_available", return_value=True), \
             patch.object(hw, "query_host_available_ram_bytes", return_value=256 * MIB), \
             patch.object(hw, "global_vram_cap_bytes", return_value=None):
            self.assertEqual(hw.query_mps_free_total_bytes(), (256 * MIB, 24 * GIB))
            mps.driver_allocated_memory = lambda: 24 * GIB
            self.assertEqual(hw.query_mps_free_total_bytes(), (0, 24 * GIB))

    def test_tail_oom_releases_tensors_before_fallback(self):
        import weakref
        refs, calls = [], []

        def step(start, stop):
            calls.append((start, stop))
            if start:
                tmp = np.empty(10)
                refs.append(weakref.ref(tmp))
                raise RuntimeError("CUDA out of memory")

        def fallback(start, stop):
            self.assertEqual((start, stop), (32, 33))
            self.assertIsNone(refs[-1]())

        with patch("shared.hardware_adapt.empty_gpu_cache_safely") as clear:
            stats = run_cuda_chunked_with_oom_fallback(33, 32, step, min_chunk=0, cpu_fallback_fn=fallback)
        self.assertEqual(calls, [(0, 32), (32, 33)])
        clear.assert_called_once()
        self.assertEqual(stats["cpu_fallback_items"], 1)
        self.assertEqual(stats["oom_retries"], 1)

    def test_single_and_cohort_jobs_respect_container_and_user_limits(self):
        from shared.compute_schedule import available_resources
        from shared.cohort_planning import available_cohort_resources
        from shared.numeric_threads import effective_cpu_threads
        from shared.hardware_adapt import query_host_available_ram_bytes

        limits = dict(cpu_limit=2, memory_available_bytes=GIB, memory_limit_bytes=8 * GIB)
        env = {"SLICERDSPACE_STAGE_CPUS": "", "SLICERDSPACE_MAX_RAM_GIB": ""}
        with patch.dict(os.environ, env), patch("sys.platform", "linux"), \
             patch("os.sched_getaffinity", create=True, return_value=set(range(64))), \
             patch("shared.hardware_adapt.linux_cgroup_limits", return_value=limits), \
             patch("shared.platform_info.available_host_ram_bytes", return_value=128 * GIB):
            self.assertEqual(available_resources(), (2, int(.7 * GIB)))
            self.assertEqual(effective_cpu_threads(default=16), 2)
            self.assertEqual(query_host_available_ram_bytes(), int(.7 * GIB))
            os.environ["SLICERDSPACE_MAX_RAM_GIB"] = "0.5"
            self.assertEqual(available_cohort_resources(.8), (2, GIB // 2))
            self.assertEqual(available_resources(), (2, GIB // 2))
            limits["memory_available_bytes"] = 0
            self.assertEqual(available_resources(), (2, 0))
            self.assertEqual(available_cohort_resources(.8), (2, 0))

    def test_cuda_oom_detection_and_chunk_halving_to_cpu_fallback(self):
        class FakeCudaOutOfMemoryError(RuntimeError):
            pass

        self.assertTrue(is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")))
        self.assertTrue(is_cuda_oom(FakeCudaOutOfMemoryError("alloc failed")))
        self.assertFalse(is_cuda_oom(ValueError("invalid shape")))

        out = np.zeros(100, dtype=np.int32)
        calls: list[tuple[str, int, int]] = []

        def cuda_step(s: int, e: int) -> None:
            calls.append(("cuda", s, e))
            if (e - s) > 16:
                raise RuntimeError("CUDA out of memory")
            if s >= 64:
                # Force floor OOM on final segment to exercise seamless CPU fallback
                raise FakeCudaOutOfMemoryError("cuBLAS out of memory")
            out[s:e] = np.arange(s, e, dtype=np.int32) + 1

        def cpu_fallback(s: int, e: int) -> None:
            calls.append(("cpu", s, e))
            out[s:e] = np.arange(s, e, dtype=np.int32) + 1

        stats = run_cuda_chunked_with_oom_fallback(
            100,
            64,
            cuda_step,
            min_chunk=16,
            cpu_fallback_fn=cpu_fallback,
        )
        np.testing.assert_array_equal(out, np.arange(1, 101, dtype=np.int32))
        self.assertGreaterEqual(stats["oom_retries"], 3)
        self.assertEqual(stats["cpu_fallback_items"], 36)
        self.assertEqual(stats["final_chunk"], 16)

    def test_modest_vram_and_ram_scaling_clamps_safely(self):
        # Simulate a modest 4 GiB laptop GPU with 1.2 GiB free VRAM
        with patch("shared.hardware_adapt.query_cuda_free_total_bytes", return_value=(int(1.2 * GIB), 4 * GIB)):
            batch_low = adaptive_cuda_scaled_batch(262144, 16384, min_batch=128, max_batch=32768)
            self.assertGreaterEqual(batch_low, 128)
            self.assertLess(batch_low, 2048)

        # Simulate a high-end 80 GiB server GPU
        with patch("shared.hardware_adapt.query_cuda_free_total_bytes", return_value=(int(76 * GIB), 80 * GIB)):
            batch_high = adaptive_cuda_scaled_batch(262144, 16384, min_batch=128, max_batch=32768)
            self.assertEqual(batch_high, 16384)
            batch_auto = adaptive_cuda_batch_size(262144, 16384, min_batch=128, max_batch=32768)
            self.assertEqual(batch_auto, 16384)

        # Simulate an 8 GiB RAM laptop vs 128 GiB workstation for z-slab streaming
        with patch("shared.hardware_adapt.query_host_available_ram_bytes", return_value=4 * GIB):
            slab_low = adaptive_cpu_slab_z((145, 174, 145, 288), default_step_z=16, min_step_z=2, bytes_per_element=32)
            self.assertGreaterEqual(slab_low, 2)
            self.assertLessEqual(slab_low, 4)

        with patch("shared.hardware_adapt.query_host_available_ram_bytes", return_value=128 * GIB):
            slab_high = adaptive_cpu_slab_z((145, 174, 145, 288), default_step_z=16, min_step_z=2, bytes_per_element=32)
            self.assertEqual(slab_high, 16)

    def test_optimal_cpu_torch_threads_and_batch_low_memory_flag(self):
        with patch.dict(os.environ, {"SLICERDSPACE_STAGE_CPUS": "4"}, clear=False):
            self.assertEqual(optimal_cpu_torch_threads(None, max_conv_threads=8), 4)
        self.assertEqual(optimal_cpu_torch_threads(32, max_conv_threads=8), 8)

        args = build_batch_parser().parse_args(["--batch-root", ".", "--scheduler", "adaptive", "--low-memory"])
        self.assertTrue(args.low_memory)
        self.assertEqual(args.scheduler, "adaptive")


@unittest.skipUnless(HAS_TORCH and HAS_DIPY and HAS_SCIPY, "Requires optional PyTorch (pip install -e '.[dl]')")
class AcceleratedNumericsParityTests(unittest.TestCase):
    def test_mppca_and_gibbs_match_dipy_reference(self):
        from dipy.denoise.gibbs import gibbs_removal
        from dipy.denoise.localpca import mppca
        from preprocessing.dipy_accel import gibbs_removal_accelerated, mppca_accelerated

        rng = np.random.default_rng(20261111)
        vol = (100.0 + 15.0 * rng.standard_normal((10, 10, 8, 12))).astype(np.float32)

        ref_den = mppca(vol.copy(), patch_radius=1, return_sigma=False)
        opt_den = mppca_accelerated(vol.copy(), patch_radius=1, device="cpu", max_workers=2)
        self.assertEqual(opt_den.shape, ref_den.shape)
        np.testing.assert_allclose(opt_den, ref_den, rtol=1e-4, atol=2e-3)

        opt_den2, opt_sig = mppca_accelerated(vol.copy(), patch_radius=1, return_sigma=True, device="cpu", max_workers=2)
        ref_den2, ref_sig = mppca(vol.copy(), patch_radius=1, return_sigma=True)
        np.testing.assert_allclose(opt_den2, ref_den2, rtol=1e-4, atol=2e-3)
        np.testing.assert_allclose(opt_sig, ref_sig, rtol=1e-4, atol=2e-3)

        ref_gibbs = gibbs_removal(vol[..., :4].copy(), slice_axis=2, n_points=3, inplace=False)
        opt_gibbs = gibbs_removal_accelerated(vol[..., :4].copy(), slice_axis=2, n_points=3, device="cpu", max_workers=2)
        # In float32 under Rosetta 2 NumPy complex64 np.abs() 1-ULP alignment jitter can flip a discrete TV tie.
        np.testing.assert_allclose(opt_gibbs, ref_gibbs, rtol=5e-4, atol=5e-2)
        self.assertGreaterEqual(float(np.mean(np.isclose(opt_gibbs, ref_gibbs, rtol=1e-5, atol=1e-4))), 0.99)
        ref_gibbs64 = gibbs_removal(vol[..., :4].astype(np.float64), slice_axis=2, n_points=3, inplace=False)
        opt_gibbs64 = gibbs_removal_accelerated(vol[..., :4].astype(np.float64), slice_axis=2, n_points=3, device="cpu", max_workers=2)
        np.testing.assert_allclose(opt_gibbs64, ref_gibbs64, rtol=1e-12, atol=1e-12)

        # Dual covariance path (dim > num_samples, e.g. 5x5x5=125 < 140) + constant/zero-patch short-circuit
        vol_dual_64 = (80.0 + 12.0 * rng.standard_normal((8, 8, 7, 140))).astype(np.float64)
        ref_dual_64, ref_dual_sig_64 = mppca(vol_dual_64.copy(), patch_radius=2, return_sigma=True, suppress_warning=True)
        opt_dual_64, opt_dual_sig_64 = mppca_accelerated(vol_dual_64.copy(), patch_radius=2, return_sigma=True, device="cpu", max_workers=2)
        np.testing.assert_allclose(opt_dual_64, ref_dual_64, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(opt_dual_sig_64, ref_dual_sig_64, rtol=1e-11, atol=1e-11)

        vol_dual_air = np.zeros((9, 9, 11, 140), dtype=np.float32)
        vol_dual_air[2:8, 2:8, 5:10, :] = (80.0 + 12.0 * rng.standard_normal((6, 6, 5, 140))).astype(np.float32)
        ref_air = mppca(vol_dual_air.copy(), patch_radius=2, return_sigma=False, suppress_warning=True)
        opt_air, opt_air_sig = mppca_accelerated(vol_dual_air.copy(), patch_radius=2, return_sigma=True, device="cpu", max_workers=2)
        np.testing.assert_allclose(opt_air, ref_air, rtol=1e-4, atol=2e-3)
        self.assertTrue(np.all(np.isfinite(opt_air_sig)))
        np.testing.assert_array_equal(opt_air[:, :, :1, :], 0.0)

        import torch

        if torch.cuda.is_available():
            cuda_dual_64, cuda_dual_sig_64 = mppca_accelerated(vol_dual_64.copy(), patch_radius=2, return_sigma=True, device="cuda")
            np.testing.assert_allclose(cuda_dual_64, ref_dual_64, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(cuda_dual_sig_64, ref_dual_sig_64, rtol=1e-10, atol=1e-10)
            cuda_air = mppca_accelerated(vol_dual_air.copy(), patch_radius=2, return_sigma=False, device="cuda")
            np.testing.assert_allclose(cuda_air, opt_air, rtol=1e-5, atol=1e-4)
            cuda_gibbs = gibbs_removal_accelerated(vol[..., :4].copy(), slice_axis=2, n_points=3, device="cuda")
            np.testing.assert_allclose(cuda_gibbs, ref_gibbs, rtol=5e-4, atol=5e-2)
            self.assertLess(float(np.mean(np.abs(cuda_gibbs - ref_gibbs)) / np.max(np.abs(ref_gibbs))), 1e-5)
            vol64_g = vol[..., :2].astype(np.float64)
            np.testing.assert_allclose(
                gibbs_removal_accelerated(vol64_g.copy(), slice_axis=2, n_points=3, device="cuda"),
                gibbs_removal(vol64_g.copy(), slice_axis=2, n_points=3, inplace=False),
                rtol=1e-11,
                atol=1e-11,
            )

    def test_batched_dki_wls_matches_per_voxel_dipy(self):
        from dipy.core.gradients import gradient_table
        from dipy.reconst.dki import DiffusionKurtosisModel
        from microstructure.dki import _fit_dki_chunk

        rng = np.random.default_rng(42)
        dirs = rng.standard_normal((60, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        bvals = np.array([0.0] * 6 + [1000.0] * 30 + [2000.0] * 30)
        bvecs = np.vstack([np.zeros((6, 3)), dirs[:30], dirs[30:]])
        gtab = gradient_table(bvals=bvals, bvecs=bvecs)
        model = DiffusionKurtosisModel(gtab, fit_method="WLS")

        # Simulate 80 realistic multi-shell voxels (> 64 triggers vectorized Cholesky path)
        d_true = 0.0008 + 0.0003 * rng.random((80, 1))
        k_true = 0.7 + 0.3 * rng.random((80, 1))
        b_col = bvals[None, :]
        signals = 500.0 * np.exp(-b_col * d_true + (1.0 / 6.0) * (b_col ** 2) * (d_true ** 2) * k_true)
        signals *= 1.0 + 0.01 * rng.standard_normal(signals.shape)
        signals = np.clip(signals, 1.0, None)

        ref_p, ref_s0 = _fit_dki_chunk(model, signals[:40], "WLS")
        ref_p2, ref_s02 = _fit_dki_chunk(model, signals[40:], "WLS")
        ref_params = np.vstack([ref_p, ref_p2])
        ref_s0_all = np.concatenate([ref_s0, ref_s02])

        opt_params, opt_s0 = _fit_dki_chunk(model, signals, "WLS")
        np.testing.assert_allclose(opt_params, ref_params, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(opt_s0, ref_s0_all, rtol=1e-6, atol=1e-7)

    def test_dti_tracking_multislab_ram_cap_matches_single_pass(self):
        import nibabel as nib
        from shared.pipeline import RawInputBundle
        from tractography.dti import DTITrackingConfig, run_dti_tracking

        rng = np.random.default_rng(7)
        dirs = rng.standard_normal((16, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        bvals = np.array([0.0, 0.0] + [1000.0] * 16)
        bvecs = np.vstack([np.zeros((2, 3)), dirs])
        # z=22 > default_step_z=16 so low-RAM cap splits into multiple z-slabs
        shape = (8, 8, 22)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[1:7, 1:7, 1:21] = 1
        d_tensor = np.array([[1.6e-3, 0.0, 0.0], [0.0, 0.35e-3, 0.0], [0.0, 0.0, 0.35e-3]])
        atten = np.exp(-np.einsum("gi,ij,gj->g", bvecs, d_tensor, bvecs) * bvals)
        dwi = np.zeros(shape + (18,), dtype=np.float32)
        for z in range(1, 21):
            # Vary scale by z so any z-slab order mismatch would scramble voxels
            dwi[1:7, 1:7, z, :] = float(500.0 + 25.0 * z) * atten[None, None, :]

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            affine = np.diag([2.0, 2.0, 2.0, 1.0])
            dwi_p = tdir / "data.nii.gz"
            mask_p = tdir / "nodif_brain_mask.nii.gz"
            bval_p = tdir / "bvals"
            bvec_p = tdir / "bvecs"
            nib.save(nib.Nifti1Image(dwi, affine), str(dwi_p))
            nib.save(nib.Nifti1Image(mask, affine), str(mask_p))
            np.savetxt(bval_p, bvals[None, :], fmt="%.1f")
            np.savetxt(bvec_p, bvecs.T, fmt="%.6f")
            raw = RawInputBundle(tdir, "sub01", tdir, dwi_p, bval_p, bvec_p, mask_p)

            res_ram = run_dti_tracking(
                DTITrackingConfig(
                    subject_id="sub01", input_root=tdir, input_bundle=raw, output_dir=tdir / "out_ram",
                    min_length_mm=4.0, max_length_mm=80.0, device="cpu", force_recompute=True, execute=True,
                )
            )
            with patch.dict(os.environ, {"SLICERDSPACE_MAX_RAM_GIB": "0.0001"}, clear=False):
                res_slab = run_dti_tracking(
                    DTITrackingConfig(
                        subject_id="sub01", input_root=tdir, input_bundle=raw, output_dir=tdir / "out_slab",
                        min_length_mm=4.0, max_length_mm=80.0, device="cpu", force_recompute=True, execute=True,
                    )
                )
            sl_ram = nib.streamlines.load(str(res_ram.streamlines_path)).streamlines
            sl_slab = nib.streamlines.load(str(res_slab.streamlines_path)).streamlines
            self.assertEqual(len(sl_ram), len(sl_slab))
            self.assertGreater(len(sl_ram), 0)
            np.testing.assert_allclose(sl_ram._data, sl_slab._data, rtol=0, atol=1e-6)


def _b2_mppca_noise_background_volume(shape, dim, seed):
    """Low-rank DWI-like signal in an ellipsoid, Rician noise everywhere (no zeroed background)."""
    rng = np.random.default_rng(seed)
    sx, sy, sz = shape
    x, y, z = np.meshgrid(np.linspace(-1, 1, sx), np.linspace(-1, 1, sy), np.linspace(-1, 1, sz), indexing="ij")
    brain = (x ** 2 / 0.8 + y ** 2 / 0.8 + z ** 2 / 0.9) < 1
    comps = np.stack([np.ones_like(x), x, y, z, x * y, np.sin(3 * x) * np.cos(2 * z)], -1)
    prof = np.abs(rng.normal(size=(6, dim)))
    prof[0] = 1.0
    sig = 800.0 * (comps @ (prof * np.array([1.0, 0.3, 0.3, 0.3, 0.2, 0.2])[:, None]))
    sig[..., 0] = 1500.0
    sig *= brain[..., None]
    n1 = rng.normal(scale=20.0, size=sig.shape)
    n2 = rng.normal(scale=20.0, size=sig.shape)
    return np.sqrt((sig + n1) ** 2 + n2 ** 2).astype(np.float32)


class MppcaCpuBatchSizingTests(unittest.TestCase):
    """Batch 2 request "MPPCA is very slow on Mac": byte-budgeted CPU patch batch, results unchanged."""

    def test_mppca_splits_wide_rows_without_changing_accumulation(self):
        from preprocessing import dipy_accel as da

        x = np.random.default_rng(64).normal(size=(15, 8, 5, 9)).astype(np.float32)
        opts = dict(rx=1, ry=1, rz=1, calc_dtype=x.dtype, out_dtype=x.dtype, max_workers=1)
        self.assertEqual(da._mppca_cpu_patch_batch(288, 125, batch_bytes=32 * MIB), 19)
        for sigma in (False, True):
            expected = da._mppca_cpu(x, patch_batch=13, return_sigma=sigma, **opts)
            with patch.object(da, "_solve_mppca_batch_numpy", wraps=da._solve_mppca_batch_numpy) as solve:
                result = da._mppca_cpu(x, patch_batch=3, return_sigma=sigma, **opts)
            self.assertEqual(max(len(call.args[0]) for call in solve.call_args_list), 3)
            for actual, ref in zip(result if sigma else (result,), expected if sigma else (expected,)):
                np.testing.assert_allclose(actual, ref, rtol=1e-6, atol=1e-6)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_mppca_torch_retry_inside_row_matches_unsplit_solve(self):
        from preprocessing import dipy_accel as da

        # Run the same tensor code on CPU. Force a failure only on a partial final row.
        x = np.random.default_rng(22).normal(size=(10, 5, 4, 6)).astype(np.float32)
        opts = dict(rx=1, ry=1, rz=1, calc_dtype=x.dtype, out_dtype=x.dtype, device="cpu", return_sigma=True)
        solve = da._solve_mppca_batch_torch
        seen = []

        def limited(patches, **kwargs):
            seen.append(len(patches))
            if len(seen) == 2:
                raise RuntimeError("CUDA out of memory")
            return solve(patches, **kwargs)

        with patch.object(da, "adaptive_cuda_scaled_batch", return_value=16):
            expected = da._mppca_cuda(x, **opts)
            with patch.object(da, "_solve_mppca_batch_torch", side_effect=limited), \
                 patch.object(da, "empty_cuda_cache_safely"):
                actual = da._mppca_cuda(x, **opts)
        self.assertEqual(seen[:3], [16, 8, 4])
        for got, ref in zip(actual, expected):
            np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)

    def test_b2_mppca_cpu_solver_batch_bounded_at_high_volume_count(self):
        # Before the fix the CPU batch was a fixed ~2048 patches (here all 26 rows = 520 patches at 288
        # volumes); the per-call working set then reached GBs per worker on real 288-volume scans.
        import preprocessing.dipy_accel as da

        seen: list[int] = []
        orig = da._solve_mppca_batch_numpy

        def spy(patches, **kwargs):
            seen.append(int(patches.shape[0]))
            return orig(patches, **kwargs)

        rng = np.random.default_rng(5)
        vol = (100.0 + 15.0 * rng.standard_normal((24, 30, 5, 288))).astype(np.float32)
        with patch.object(da, "_solve_mppca_batch_numpy", side_effect=spy):
            da.mppca_accelerated(vol, patch_radius=2, device="cpu", max_workers=1)
        self.assertTrue(seen)
        nx_c = 24 - 4
        # 192 MiB per-worker budget / (125 samples * 288 volumes * 8 B * 6 arrays) = 116 patches -> 5 rows of 20.
        self.assertLessEqual(max(seen), 116)
        self.assertEqual(max(seen) % nx_c, 0)

    def test_b2_mppca_cpu_patch_batch_monotone_and_bounded(self):
        from preprocessing.dipy_accel import (
            _MPPCA_CPU_MAX_PATCH_BATCH,
            _MPPCA_CPU_MIN_PATCH_BATCH,
            MPPCA_CPU_BATCH_BYTES,
            _mppca_cpu_patch_batch,
        )

        self.assertEqual(_MPPCA_CPU_MAX_PATCH_BATCH, 2048)
        self.assertGreater(_MPPCA_CPU_MIN_PATCH_BATCH, 0)
        self.assertGreater(MPPCA_CPU_BATCH_BYTES, 0)
        dims = [1, 2, 6, 12, 31, 64, 100, 125, 126, 150, 200, 288, 500, 1000, 5000, 100000]
        for num_samples in (27, 125):
            sizes = [_mppca_cpu_patch_batch(d, num_samples) for d in dims]
            for d, n in zip(dims, sizes):
                self.assertIsInstance(n, int)
                self.assertGreaterEqual(n, _MPPCA_CPU_MIN_PATCH_BATCH, (d, num_samples))
                self.assertLessEqual(n, _MPPCA_CPU_MAX_PATCH_BATCH, (d, num_samples))
            for a, b in zip(sizes, sizes[1:]):
                self.assertGreaterEqual(a, b, (num_samples, sizes))
        # Values the report quotes (5x5x5 patch): 31 and 100 volumes -> 268, 288 volumes -> 116.
        self.assertEqual(_mppca_cpu_patch_batch(31, 125), 268)
        self.assertEqual(_mppca_cpu_patch_batch(100, 125), 268)
        self.assertEqual(_mppca_cpu_patch_batch(288, 125), 116)
        self.assertEqual(_mppca_cpu_patch_batch(100000, 125), _MPPCA_CPU_MIN_PATCH_BATCH)

    def test_b2_mppca_cpu_new_batch_matches_old_batch_rule(self):
        # Same input, same max_workers: the old fixed 2048-patch rule versus the byte-budgeted batch.
        # Only the float32 accumulation order may change (decision 2 tolerance 5e-6 of the max signal).
        from preprocessing.dipy_accel import _mppca_cpu, _mppca_cpu_patch_batch, mppca_accelerated

        shape = (64, 12, 7)
        nx_c, ny_c = shape[0] - 4, shape[1] - 4
        for dim in (31, 150):
            with self.subTest(dim=dim):
                old_rows = min(ny_c, 2048 // nx_c)
                new_rows = _mppca_cpu_patch_batch(dim, 125) // nx_c
                self.assertEqual(old_rows, ny_c)
                self.assertLess(new_rows, ny_c)  # the y-chunking really differs
                vol = _b2_mppca_noise_background_volume(shape, dim, seed=11 + dim)
                self.assertGreater(float(vol[0, 0, 0].min()), 0.0)  # noise background, not zeroed
                old_den, old_sig = _mppca_cpu(
                    vol, rx=2, ry=2, rz=2, return_sigma=True, calc_dtype=np.dtype(np.float32),
                    out_dtype=vol.dtype, max_workers=2, patch_batch=2048,
                )
                new_den, new_sig = mppca_accelerated(vol, patch_radius=2, return_sigma=True, device="cpu", max_workers=2)
                self.assertEqual(new_den.dtype, old_den.dtype)
                self.assertEqual(new_sig.dtype, old_sig.dtype)
                sig_max = float(np.abs(vol).max())
                den_rel = float(np.abs(new_den.astype(np.float64) - old_den).max()) / sig_max
                sigma_rel = float(np.abs(new_sig.astype(np.float64) - old_sig).max()) / float(np.abs(old_sig).max())
                self.assertLessEqual(den_rel, 5e-6)
                self.assertLessEqual(sigma_rel, 5e-6)


if __name__ == "__main__":
    unittest.main()
