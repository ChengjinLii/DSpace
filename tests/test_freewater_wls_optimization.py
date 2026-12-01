"""The diagonal-free adapter must not change author parameters or edge cases."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dipy.reconst import fwdti
import nibabel as nib
import numpy as np

from microstructure.freewater_wls import wls_batch_fit, wls_iter
from microstructure.pipeline import MicrostructureConfig, _compute_free_water_maps, _output_paths
from shared.pipeline import RawInputBundle
from tests import test_freewater_dispatch as fixtures


class FreeWaterWLSOptimizationTests(unittest.TestCase):
    def test_auto_gpu_failure_records_the_device_that_produced_the_maps(self):
        model, _, signals = fixtures.FreeWaterDispatchTests().case("WLS")
        dwi = signals[:4].astype(np.float32).reshape((2, 1, 2, -1))
        affine = np.diag([-1, 1, 1, 1])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = RawInputBundle(
                subject_root=root, subject_id="subject", input_dir=root,
                dwi_path=root / "dwi.nii.gz", bval_path=root / "dwi.bval",
                bvec_path=root / "dwi.bvec", mask_path=root / "mask.nii.gz",
            )
            nib.save(nib.Nifti1Image(dwi, affine), bundle.dwi_path)
            nib.save(nib.Nifti1Image(np.ones(dwi.shape[:3], dtype=np.uint8), affine), bundle.mask_path)
            np.savetxt(bundle.bval_path, model.gtab.bvals[None])
            np.savetxt(bundle.bvec_path, model.gtab.bvecs.T)

            def run(device, name):
                config = MicrostructureConfig(
                    "subject", bundle, None, root / name,
                    free_water_device=device, free_water_chunk_size=1,
                )
                paths = _output_paths(config.subject_id, config.output_dir)
                _compute_free_water_maps(config=config, paths=paths)
                return paths

            reference = run("cpu", "reference")
            for backend_error in ("CUDA out of memory", "CUDA error: launch timed out and was terminated"):
                with self.subTest(backend_error=backend_error):
                    def fail_cuda(*args, **kwargs):
                        raise RuntimeError(backend_error)

                    fake_torch = SimpleNamespace(
                        cuda=SimpleNamespace(is_available=lambda: True), float64=np.float64,
                        device=lambda name: name, as_tensor=fail_cuda,
                    )
                    with patch.dict(sys.modules, {"torch": fake_torch}):
                        paths = run("auto", "auto")
                        with self.assertRaisesRegex(RuntimeError, backend_error):
                            wls_batch_fit(model, signals, device="cuda:0")

                    record = json.loads(paths["free_water_qc"].read_text(encoding="utf-8"))["fit_implementation"]
                    self.assertEqual(record["device"], "cpu")
                    self.assertEqual(record["devices_used"], ["cpu"])
                    self.assertEqual(record["requested_device"], "auto")
                    self.assertTrue(record["resolved_device"].startswith("cuda"))
                    self.assertEqual(record["resolved_device"], record["fallback_from"])
                    self.assertTrue(record["device_fallback"])
                    np.testing.assert_array_equal(
                        nib.load(paths["fwf"]).get_fdata(), nib.load(reference["fwf"]).get_fdata()
                    )

    def test_layout_dtype_and_refinement_options_match_author(self):
        author, _, signals = fixtures.FreeWaterDispatchTests().case('WLS')
        design = author.design_matrix
        strided = np.repeat(design, 2, axis=1)[:, ::2]
        for source in (design, np.asfortranarray(design), strided):
            for dtype in (np.float32, np.float64):
                for options in ({}, {'piterations': 1}, {'piterations': 2}, {'piterations': 4},
                                {'Diso': .0025}, {'mdreg': 0}, {'min_signal': .001}):
                    with self.subTest(dtype=dtype, options=options):
                        before = source.copy()
                        for observed in signals.astype(dtype):
                            s0 = observed[:6].mean()
                            expected = fwdti.wls_iter(source, observed, s0, **options)
                            actual = wls_iter(source, observed, s0, **options)
                            np.testing.assert_array_equal(actual, expected)
                        np.testing.assert_array_equal(source, before)

    def test_finite_fast_path_never_constructs_dense_diagonal(self):
        author, _, signals = fixtures.FreeWaterDispatchTests().case('WLS')
        observed = signals[0]
        with patch.object(np, 'diag', side_effect=AssertionError('dense diagonal allocated')):
            actual = wls_iter(author.design_matrix, observed, observed[:6].mean())
        expected = fwdti.wls_iter(author.design_matrix, observed, observed[:6].mean())
        np.testing.assert_array_equal(actual, expected)

    def test_rank_deficiency_and_low_signal_decisions_preserved(self):
        author, _, signals = fixtures.FreeWaterDispatchTests().case('WLS')
        design = author.design_matrix.copy()
        design[:, 1] = design[:, 0]
        for observed, s0 in ((signals[0], 1000.), (signals[0], 1e-9),
                             (np.full_like(signals[0], 1e-9), 1e-9)):
            with np.errstate(all='ignore'):
                np.testing.assert_array_equal(wls_iter(design, observed, s0), fwdti.wls_iter(design, observed, s0))

    def test_negative_observations_keep_author_floor_policy(self):
        author, _, signals = fixtures.FreeWaterDispatchTests().case('WLS')
        for scale in (.1, 1., 10.):
            observed = signals[0].copy()
            observed[10] = -100 * scale
            np.testing.assert_array_equal(wls_iter(author.design_matrix, observed, observed[:6].mean()),
                                          fwdti.wls_iter(author.design_matrix, observed, observed[:6].mean()))

    def test_nonfinite_zero_and_unqualified_dtype_fall_back(self):
        author, _, signals = fixtures.FreeWaterDispatchTests().case('WLS')
        examples = [signals[0].astype(np.float16), np.zeros_like(signals[0]),
                    np.full_like(signals[0], 1e-200), np.full_like(signals[0], 1e200)]
        for value in (0., np.nan, np.inf):
            source = signals[0].copy()
            source[10] = value
            examples.append(source)
        for source in examples:
            with patch.object(fwdti, 'wls_iter', return_value='author-fallback') as fallback:
                self.assertEqual(wls_iter(author.design_matrix, source, 1000.), 'author-fallback')
                self.assertEqual(fallback.call_count, 1)


if __name__ == '__main__':
    unittest.main()
