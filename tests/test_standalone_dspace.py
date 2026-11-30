"""Comprehensive standalone verification suite for DSpace (zero 3D Slicer dependency).

Verifies:
1. Full-repository AST & regex zero-Slicer static audit across every Python file.
2. Pure-Python vectorized LS/WLS DTI estimator, scalars, DEC, and NRRD roundtrip.
3. Pure-Python SimpleITK Rigid -> Affine registration, inverse .tfm, and resampling (including .mgz).
4. Pure-Python SimpleITK + VTK WMA transform hardening (forward & inverse RAS<->LPS parity).
5. Pure-Python oblique-grid NRRD <-> NIfTI+FSL lossless import and UKF NRRD export.
6. Pure-Python FreeSurfer LUT and artifact fingerprinting (`shared.qc_utils`).
7. Standalone environment doctor (`run_environment_doctor`) without Slicer.
8. End-to-end single-subject execution (`run_subject_pipeline.py`) and adaptive cohort
   batch execution (`scripts/run_batch_pipeline.py`) on synthetic multi-shell DWI data.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import nrrd
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_synthetic_multishell_dwi(
    shape: tuple[int, int, int] = (10, 10, 8),
    *,
    oblique: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a physically realistic 2-shell (b=0, 1000, 2000) synthetic DWI volume."""
    rng = np.random.default_rng(seed)

    # 3 b0 + 15 directions at b=1000 + 15 directions at b=2000 = 33 volumes
    golden = np.pi * (3.0 - math.sqrt(5.0))
    dirs15 = []
    for i in range(15):
        y = 1.0 - (i / 14.0) * 1.9 + 0.05
        y = max(-0.98, min(0.98, y))
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        v = np.array([math.cos(theta) * r, y, math.sin(theta) * r], dtype=np.float64)
        v /= np.linalg.norm(v)
        dirs15.append(v)
    dirs15 = np.asarray(dirs15, dtype=np.float64)

    bvecs = np.vstack([np.zeros((3, 3), dtype=np.float64), dirs15, dirs15])
    bvals = np.concatenate([np.zeros(3), np.full(15, 1000.0), np.full(15, 2000.0)])

    # Ellipsoidal brain mask centered inside the volume
    grid = np.indices(shape, dtype=np.float64)
    center = np.array(shape, dtype=np.float64)[:, None, None, None] / 2.0 - 0.5
    radii = np.array(shape, dtype=np.float64)[:, None, None, None] * 0.38
    dist2 = np.sum(((grid - center) / radii) ** 2, axis=0)
    mask = dist2 <= 1.0

    # Anisotropic white-matter-like tensor + modest kurtosis decay
    D = np.diag([1.6e-3, 0.45e-3, 0.45e-3])
    q_D_q = np.einsum("ij,jk,ik->i", bvecs, D, bvecs)
    kurtosis_term = (1.0 / 6.0) * (bvals**2) * (0.7e-3**2) * 0.65
    attenuation = np.exp(-bvals * q_D_q + np.minimum(kurtosis_term, 0.35 * bvals * q_D_q))
    attenuation[bvals == 0] = 1.0

    data = np.zeros((*shape, len(bvals)), dtype=np.float32)
    s0 = np.where(mask, 1000.0, 15.0)
    data = (s0[..., None] * attenuation[None, None, None, :]).astype(np.float32)
    noise = rng.normal(0.0, 2.5, size=data.shape).astype(np.float32)
    data = np.clip(data + noise, 1.0, None)

    if oblique:
        ang = math.radians(22.0)
        rot = np.array(
            [
                [math.cos(ang), -math.sin(ang), 0.0],
                [math.sin(ang), math.cos(ang), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        affine = np.eye(4, dtype=np.float64)
        affine[:3, :3] = rot @ np.diag([2.0, 2.0, 2.0])
        affine[:3, 3] = [-10.0, -10.0, -8.0]
    else:
        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        affine[:3, 3] = [-10.0, -10.0, -8.0]

    return data, affine, bvals, bvecs, mask.astype(np.uint8)


def _write_fsl_subject(
    subject_root: Path,
    *,
    shape: tuple[int, int, int] = (10, 10, 8),
    oblique: bool = False,
    seed: int = 42,
) -> Path:
    data, affine, bvals, bvecs, mask = _make_synthetic_multishell_dwi(
        shape=shape, oblique=oblique, seed=seed
    )
    input_dir = subject_root / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), str(input_dir / "data.nii.gz"))
    nib.save(nib.Nifti1Image(mask, affine), str(input_dir / "nodif_brain_mask.nii.gz"))
    (input_dir / "bvals").write_text(
        " ".join(f"{b:.0f}" for b in bvals) + "\n", encoding="utf-8"
    )
    bvec_lines = [" ".join(f"{val:.8f}" for val in bvecs[:, axis]) for axis in range(3)]
    (input_dir / "bvecs").write_text("\n".join(bvec_lines) + "\n", encoding="utf-8")
    return subject_root


class ZeroSlicerAuditTests(unittest.TestCase):
    """Static AST + pattern gate proving zero 3D Slicer dependency across the repository."""

    FORBIDDEN_IMPORT_MODULES = frozenset(
        {
            "slicer",
            "qt",
            "ctk",
            "PythonQt",
            "MRMLCorePython",
            "MRMLCLIPython",
            "SlicerBaseLogicPython",
            "shared.bundled_python",
            "shared.result_scene",
            "shared.teem_dti",
        }
    )

    FORBIDDEN_PATTERNS = (
        re.compile(r"\bPythonSlicer\b"),
        re.compile(r"\bDWIToDTIEstimation\b"),
        re.compile(r"\bDiffusionTensorScalarMeasurements\b"),
        re.compile(r"\bBRAINSFit\b"),
        re.compile(r"\bResampleScalarVectorDWIVolume\b"),
        re.compile(r"\bDWIConvert\b"),
        re.compile(r"\bFiberTractMeasurements\b"),
        re.compile(r"\blibteem\b"),
        re.compile(r"\bvtkMRML"),
        re.compile(r"\b--slicer-executable\b"),
        re.compile(r"\b--wma-use-virtual-x\b"),
    )

    def test_zero_slicer_imports_and_patterns(self) -> None:
        py_files = sorted(
            p
            for p in REPO_ROOT.rglob("*.py")
            if ".git" not in p.parts and "tests" not in p.parts
        )
        self.assertGreater(len(py_files), 250)

        syntax_errors: list[str] = []
        forbidden_imports: list[str] = []
        pattern_hits: list[str] = []

        for py_path in py_files:
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            source = py_path.read_text(encoding="utf-8-sig")
            try:
                tree = ast.parse(source, filename=rel)
            except SyntaxError as exc:
                syntax_errors.append(f"{rel}:{exc.lineno}: {exc.msg}")
                continue

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if alias.name in self.FORBIDDEN_IMPORT_MODULES or top in self.FORBIDDEN_IMPORT_MODULES:
                            forbidden_imports.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if node.module in self.FORBIDDEN_IMPORT_MODULES or top in self.FORBIDDEN_IMPORT_MODULES:
                        forbidden_imports.append(f"{rel}:{node.lineno}: from {node.module} import ...")

            # Allow FiberTractMeasurements only as optional user-supplied external binary name
            for lineno, line in enumerate(source.splitlines(), start=1):
                for pat in self.FORBIDDEN_PATTERNS:
                    if pat.pattern == r"\bFiberTractMeasurements\b" and rel in {
                        "shared/run_subject_pipeline_cli.py",
                        "tractography/wma.py",
                        "tractography/wma_native_measures.py",
                        "shared/environment.py",
                        "shared/dependency_config.py",
                        "scripts/run_wma_atlas.py",
                    }:
                        continue
                    if pat.search(line):
                        pattern_hits.append(f"{rel}:{lineno}: {pat.pattern} -> {line.strip()[:90]}")

        self.assertEqual(syntax_errors, [], f"Syntax errors found: {syntax_errors}")
        self.assertEqual(forbidden_imports, [], f"Forbidden Slicer imports found: {forbidden_imports}")
        self.assertEqual(pattern_hits, [], f"Forbidden Slicer pattern hits found: {pattern_hits}")


class PurePythonDTIEstimatorTests(unittest.TestCase):
    """Verify pure-Python vectorized LS/WLS DTI estimator, scalars, DEC, and NRRD roundtrip."""

    def test_builtin_self_check_passes(self) -> None:
        from shared.dti_estimator import self_check

        report = self_check()
        self.assertEqual(report["status"], "ok")
        self.assertLess(report["LS"]["max_tensor_error"], 1e-12)
        self.assertLess(report["WLS"]["max_tensor_error"], 1e-10)

    def test_file_roundtrip_wls_scalars_and_dec(self) -> None:
        from shared.dti_estimator import estimate_file
        from tractography.ukf import write_lossless_ukf_nrrd
        from shared.pipeline import RawInputBundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subj = _write_fsl_subject(root / "sub-01", shape=(8, 8, 6), oblique=True)
            raw = RawInputBundle(
                subject_root=subj,
                subject_id="sub-01",
                input_dir=subj / "input",
                dwi_path=subj / "input" / "data.nii.gz",
                bval_path=subj / "input" / "bvals",
                bvec_path=subj / "input" / "bvecs",
                mask_path=subj / "input" / "nodif_brain_mask.nii.gz",
            )
            dwi_nrrd = root / "dwi.nhdr"
            mask_nrrd = root / "mask.nrrd"
            write_lossless_ukf_nrrd(raw, dwi_nrrd, mask_nrrd)

            tensor_out = root / "DTI.nrrd"
            b0_out = root / "b0.nrrd"
            fa_out = root / "DTI_FA.nrrd"
            md_out = root / "DTI_MD.nrrd"
            dec_out = root / "DTI_DEC.nrrd"

            estimate_file(
                dwi_path=dwi_nrrd,
                tensor_path=tensor_out,
                baseline_path=b0_out,
                method="wls",
                threads=2,
                scalar_outputs={
                    "FractionalAnisotropy": fa_out,
                    "MeanDiffusivity": md_out,
                },
                dec_path=dec_out,
            )

            for path in (tensor_out, b0_out, fa_out, md_out, dec_out):
                self.assertTrue(path.is_file(), f"Missing expected DTI output: {path}")

            fa_data, _ = nrrd.read(str(fa_out))
            md_data, _ = nrrd.read(str(md_out))
            dec_data, _ = nrrd.read(str(dec_out))
            self.assertEqual(fa_data.shape, (8, 8, 6))
            self.assertEqual(dec_data.shape, (3, 8, 8, 6))
            center_fa = float(fa_data[4, 4, 3])
            center_md = float(md_data[4, 4, 3])
            # Ground truth D = diag(1.6e-3, 0.45e-3, 0.45e-3): FA ~ 0.64, MD ~ 0.83e-3
            self.assertGreater(center_fa, 0.45)
            self.assertLess(center_fa, 0.85)
            self.assertGreater(center_md, 0.4e-3)
            self.assertLess(center_md, 1.3e-3)


class PurePythonITKRegistrationTests(unittest.TestCase):
    """Verify SimpleITK Rigid -> Affine registration, inverse .tfm, and .mgz resampling."""

    def test_register_inverse_and_resample_including_mgz(self) -> None:
        import SimpleITK as sitk
        from shared.itk_registration import (
            register_b0_to_atlas,
            resample_volume_with_transform,
            write_inverse_transform,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Multi-compartment 3D brain phantom (cortex + white matter + asymmetric ventricles)
            zz, yy, xx = np.mgrid[0:32, 0:32, 0:32]

            def _make_phantom(dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> np.ndarray:
                x, y, z = xx - 16.0 - dx, yy - 16.0 - dy, zz - 16.0 - dz
                brain = ((x / 11.0) ** 2 + (y / 13.0) ** 2 + (z / 10.0) ** 2) <= 1.0
                wm = ((x / 8.0) ** 2 + (y / 10.0) ** 2 + (z / 7.0) ** 2) <= 1.0
                v1 = (((x - 2.0) / 2.0) ** 2 + (y / 4.0) ** 2 + (z / 2.5) ** 2) <= 1.0
                v2 = (((x + 2.5) / 2.2) ** 2 + ((y - 1.0) / 3.5) ** 2 + (z / 2.5) ** 2) <= 1.0
                vol = np.zeros((32, 32, 32), dtype=np.float32)
                vol[brain] = 80.0
                vol[wm] = 140.0
                vol[v1 | v2] = 220.0
                return vol

            fixed_arr = _make_phantom(0.0, 0.0, 0.0)
            moving_arr = _make_phantom(1.5, -1.0, 0.5)

            fixed_img = sitk.GetImageFromArray(fixed_arr)
            fixed_img.SetSpacing((2.0, 2.0, 2.0))
            moving_img = sitk.GetImageFromArray(moving_arr)
            moving_img.SetSpacing((2.0, 2.0, 2.0))

            fixed_path = root / "atlas.nii.gz"
            moving_path = root / "b0.nii.gz"
            sitk.WriteImage(fixed_img, str(fixed_path))
            sitk.WriteImage(moving_img, str(moving_path))

            tfm_path = root / "atlas_to_b0.tfm"
            inv_tfm_path = root / "b0_to_atlas.tfm"
            register_b0_to_atlas(fixed_path, moving_path, tfm_path, threads=2)
            self.assertTrue(tfm_path.is_file())
            write_inverse_transform(tfm_path, inv_tfm_path)
            self.assertTrue(inv_tfm_path.is_file())

            # Verify recovered sub-voxel translation ([+3.0, -2.0, +1.0] mm) and improved alignment
            reg_tx = sitk.ReadTransform(str(tfm_path))
            trans = np.asarray(reg_tx.GetTranslation(), dtype=np.float64)
            self.assertLess(float(np.max(np.abs(trans - np.array([3.0, -2.0, 1.0])))), 0.35)

            resampled_path = root / "b0_in_atlas.nii.gz"
            resample_volume_with_transform(
                moving_path, fixed_path, tfm_path, resampled_path, interpolation="linear", threads=2
            )
            resampled_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(resampled_path)))
            err_before = float(np.mean(np.abs(moving_arr - fixed_arr)))
            err_after = float(np.mean(np.abs(resampled_arr - fixed_arr)))
            self.assertLess(err_after, err_before * 0.5)

            # Also verify transparent .mgz reading via nibabel bridge
            mgz_path = root / "labels.mgz"
            label_data = (fixed_arr.transpose(2, 1, 0) > 40.0).astype(np.int16)
            nib.save(nib.MGHImage(label_data, np.diag([-2.0, -2.0, 2.0, 1.0])), str(mgz_path))
            mgz_resampled = root / "labels_resampled.nii.gz"
            resample_volume_with_transform(
                mgz_path, moving_path, inv_tfm_path, mgz_resampled, interpolation="nn", threads=2
            )
            self.assertTrue(mgz_resampled.is_file())
            out_labels = sitk.GetArrayFromImage(sitk.ReadImage(str(mgz_resampled)))
            self.assertGreater(int(np.count_nonzero(out_labels)), 0)


class PurePythonWMAHardenTransformTests(unittest.TestCase):
    """Verify pure-Python SimpleITK + VTK WMA polydata transform hardening (zero Slicer/Xvfb)."""

    def test_forward_inverse_roundtrip_and_space_ras(self) -> None:
        import SimpleITK as sitk
        import vtk
        from scripts.run_wma_harden_transform import harden_transform

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Non-trivial 3D affine transform in ITK LPS space
            tx = sitk.AffineTransform(3)
            tx.SetMatrix((0.96, -0.18, 0.05, 0.15, 0.98, -0.07, -0.04, 0.09, 1.03))
            tx.SetTranslation((4.5, -3.2, 2.1))
            tfm_path = root / "reg.tfm"
            sitk.WriteTransform(tx, str(tfm_path))

            # Build synthetic 2-streamline VTK polydata in RAS
            raw_pts = np.array(
                [
                    [10.0, -5.0, 12.0],
                    [12.5, -3.0, 14.0],
                    [15.0, -1.0, 16.5],
                    [-8.0, 6.0, -4.0],
                    [-6.0, 8.5, -2.0],
                ],
                dtype=np.float64,
            )
            vtk_pts = vtk.vtkPoints()
            for p in raw_pts:
                vtk_pts.InsertNextPoint(*p)
            lines = vtk.vtkCellArray()
            for ids in ([0, 1, 2], [3, 4]):
                lines.InsertNextCell(len(ids))
                for idx in ids:
                    lines.InsertCellPoint(idx)
            pd = vtk.vtkPolyData()
            pd.SetPoints(vtk_pts)
            pd.SetLines(lines)
            in_vtp = root / "bundle.vtp"
            writer = vtk.vtkXMLPolyDataWriter()
            writer.SetFileName(str(in_vtp))
            writer.SetInputData(pd)
            writer.Write()

            fwd_dir = root / "fwd"
            inv_dir = root / "inv"
            fwd_out = harden_transform(in_vtp, tfm_path, "0", fwd_dir)
            inv_out = harden_transform(fwd_out, tfm_path, "1", inv_dir)

            reader = vtk.vtkXMLPolyDataReader()
            reader.SetFileName(str(inv_out))
            reader.Update()
            roundtrip_pd = reader.GetOutput()
            roundtrip_pts = np.array(
                [roundtrip_pd.GetPoint(i) for i in range(roundtrip_pd.GetNumberOfPoints())],
                dtype=np.float64,
            )
            max_err = float(np.max(np.abs(roundtrip_pts - raw_pts)))
            self.assertLess(max_err, 1e-5)

            space_arr = roundtrip_pd.GetFieldData().GetAbstractArray("SPACE")
            self.assertIsNotNone(space_arr)
            self.assertEqual(space_arr.GetValue(0), "RAS")


class PurePythonObliqueNRRDRoundtripTests(unittest.TestCase):
    """Verify pure-Python oblique NIfTI+FSL <-> NRRD gradient-frame preservation (<0.01 deg)."""

    def test_ukf_nrrd_export_and_input_import_roundtrip(self) -> None:
        from shared.gradient_frame import axis_angle_degrees, fsl_to_world
        from shared.input_import import InputImportConfig, prepare_inputs
        from shared.pipeline import RawInputBundle
        from tractography.ukf import write_lossless_ukf_nrrd

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig_subj = _write_fsl_subject(root / "orig_sub", shape=(8, 8, 6), oblique=True)
            raw = RawInputBundle(
                subject_root=orig_subj,
                subject_id="orig_sub",
                input_dir=orig_subj / "input",
                dwi_path=orig_subj / "input" / "data.nii.gz",
                bval_path=orig_subj / "input" / "bvals",
                bvec_path=orig_subj / "input" / "bvecs",
                mask_path=orig_subj / "input" / "nodif_brain_mask.nii.gz",
            )
            nrrd_dwi = root / "oblique_dwi.nhdr"
            nrrd_mask = root / "oblique_mask.nrrd"
            write_lossless_ukf_nrrd(raw, nrrd_dwi, nrrd_mask)
            self.assertTrue(nrrd_dwi.is_file())

            imported_root = root / "imported_sub"
            prepare_inputs(
                InputImportConfig(
                    source=nrrd_dwi,
                    subject_root=imported_root,
                    subject_id="imported_sub",
                    source_kind="nrrd",
                    dry_run=False,
                )
            )
            orig_img = nib.load(str(raw.dwi_path))
            imp_img = nib.load(str(imported_root / "input" / "data.nii.gz"))
            orig_bvals = np.loadtxt(str(raw.bval_path))
            imp_bvals = np.loadtxt(str(imported_root / "input" / "bvals"))
            orig_bvecs = np.loadtxt(str(raw.bvec_path)).T
            imp_bvecs = np.loadtxt(str(imported_root / "input" / "bvecs")).T

            self.assertLess(float(np.max(np.abs(orig_bvals - imp_bvals))), 1e-2)
            nz = orig_bvals > 50.0
            world_orig = fsl_to_world(orig_bvecs[nz], orig_img.affine)
            world_imp = fsl_to_world(imp_bvecs[nz], imp_img.affine)
            max_angle = float(np.max(axis_angle_degrees(world_orig, world_imp)))
            self.assertLess(max_angle, 0.01)


class PurePythonQCAndDoctorTests(unittest.TestCase):
    """Verify qc_utils and environment doctor work natively without Slicer."""

    def test_qc_utils_lut_and_fingerprint(self) -> None:
        from shared.qc_utils import (
            FREESURFER_LUT,
            artifact_fingerprint_matches,
            compute_artifact_fingerprint,
        )

        self.assertTrue(FREESURFER_LUT.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "artifact.txt"
            sample.write_text("dspace-standalone", encoding="utf-8")
            fp = compute_artifact_fingerprint(sample)
            self.assertTrue(artifact_fingerprint_matches(fp, sample))

    def test_environment_doctor_runs_without_slicer(self) -> None:
        from shared.environment import EnvironmentDoctorConfig, run_environment_doctor

        result = run_environment_doctor(
            EnvironmentDoctorConfig(
                targets=("microstructure",),
                repo_root=REPO_ROOT,
                run_free_water=True,
                run_dki=True,
                brain_mask_backend="provided",
            )
        )
        payload = result.to_dict()
        self.assertIn("dependencies", payload)
        self.assertEqual(payload["targets"], ["microstructure"])
        self.assertEqual(payload["summary"]["blocker_count"], 0)

    def test_dicom_series_scan_with_pydicom(self) -> None:
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
        from shared.dicom_input import scan_series

        with tempfile.TemporaryDirectory() as tmp:
            dicom_dir = Path(tmp) / "se005"
            dicom_dir.mkdir(parents=True, exist_ok=True)
            series_uid = generate_uid()
            file_meta = FileMetaDataset()
            file_meta.MediaStorageSOPClassUID = MRImageStorage
            file_meta.MediaStorageSOPInstanceUID = generate_uid()
            file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds = FileDataset(str(dicom_dir / "IM0001.dcm"), {}, file_meta=file_meta, preamble=b"\x00" * 128)
            ds.SOPClassUID = MRImageStorage
            ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
            ds.SeriesInstanceUID = series_uid
            ds.SeriesDescription = "ep2d_diff_dwi"
            ds.SeriesNumber = 5
            ds.save_as(str(dicom_dir / "IM0001.dcm"))

            found = scan_series(dicom_dir)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["uid"], series_uid)
            self.assertEqual(found[0]["description"], "ep2d_diff_dwi")


class EndToEndStandaloneExecutionTests(unittest.TestCase):
    """Run real single-subject and adaptive cohort batch pipelines end-to-end in plain Python."""

    def test_single_subject_microstructure_execute_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subj = _write_fsl_subject(root / "sub-e2e", shape=(10, 10, 8), seed=7)
            cmd = [
                sys.executable,
                str(REPO_ROOT / "run_subject_pipeline.py"),
                "--subject-root",
                str(subj),
                "--subject-id",
                "sub-e2e",
                "--run-name",
                "E2E",
                "--targets",
                "microstructure",
                "--microstructure-stages",
                "dti,freewater,dki",
                "--dki-fit-method",
                "MKCURVE",
                "--brain-mask-backend",
                "provided",
                "--skip-environment-check",
                "--print-manifest-only",
                "--execute",
            ]
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
                timeout=300,
            )
            self.assertEqual(
                completed.returncode,
                0,
                f"Single-subject CLI failed.\nSTDOUT:\n{completed.stdout[-2000:]}\nSTDERR:\n{completed.stderr[-2000:]}",
            )
            non_empty_lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
            self.assertTrue(non_empty_lines, "Missing manifest path output")
            manifest_path = Path(non_empty_lines[-1])
            self.assertTrue(manifest_path.is_file(), f"Manifest file not found: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "completed")

            from shared.io_layout import subject_layout

            layout = subject_layout(subj)
            self.assertTrue(any(layout.diffusion_tensor.glob("*FA*.nii.gz")))
            self.assertTrue(any(layout.free_water.glob("*.nii.gz")))
            self.assertTrue(any(layout.diffusion_kurtosis.glob("*MK*.nii.gz")))

    def test_adaptive_cohort_batch_execute_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch_root = root / "cohort"
            out_root = root / "cohort_outputs"
            _write_fsl_subject(batch_root / "sub-A", shape=(8, 8, 6), seed=11)
            _write_fsl_subject(batch_root / "sub-B", shape=(8, 8, 6), seed=23)

            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_batch_pipeline.py"),
                "--batch-root",
                str(batch_root),
                "--output-root",
                str(out_root),
                "--run-name",
                "CohortE2E",
                "--scheduler",
                "adaptive",
                "--jobs",
                "2",
                "--batch-cpus",
                "2",
                "--batch-memory-gb",
                "4",
                "--execute",
                "--targets",
                "microstructure",
                "--microstructure-stages",
                "dti",
                "--brain-mask-backend",
                "provided",
                "--skip-environment-check",
            ]
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
                timeout=300,
            )
            self.assertEqual(
                completed.returncode,
                0,
                f"Batch CLI failed.\nSTDOUT:\n{completed.stdout[-2000:]}\nSTDERR:\n{completed.stderr[-2000:]}",
            )
            manifest_line = [
                line for line in completed.stdout.splitlines() if line.startswith("[Batch] manifest:")
            ]
            self.assertTrue(manifest_line, f"Missing batch manifest line in stdout:\n{completed.stdout[-1000:]}")
            batch_manifest = Path(manifest_line[-1].split(":", 1)[1].strip())
            self.assertTrue(batch_manifest.is_file())
            record = json.loads(batch_manifest.read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["scheduler"], "adaptive")
            self.assertEqual(record["subject_status_counts"].get("completed"), 2)


if __name__ == "__main__":
    unittest.main()
