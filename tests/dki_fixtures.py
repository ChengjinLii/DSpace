"""Shared synthetic DKI test fixtures (SYNTHETIC ONLY, not clinical evidence)."""

from __future__ import annotations

from pathlib import Path
import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst.dki import DiffusionKurtosisModel
from dipy.sims.voxel import dki_signal


AFFINE = np.array([[-1.25, 0, 0, 8], [0, 1.5, 0, -11], [0, 0, 2, 4], [0, 0, 0, 1]], dtype=float)
SPATIAL_SHAPE = (2, 3, 2)
METRICS = ("fa", "md", "ad", "rd", "mk", "ak", "rk", "mkt", "rtk", "kfa")


def synthetic_gradients() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(80123)
    directions = rng.normal(size=(30, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    bvals = np.r_[np.zeros(4), np.repeat([1000.0, 2000.0, 3000.0], 30)]
    bvecs = np.vstack((np.zeros((4, 3)), np.tile(directions, (3, 1))))
    return bvals, bvecs


def synthetic_case(*, noisy: bool = False) -> dict[str, np.ndarray]:
    """Known constant directional kurtosis; no noise unless explicitly requested."""
    bvals, bvecs = synthetic_gradients()
    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=50)
    data = np.empty((*SPATIAL_SHAPE, len(bvals)), dtype=np.float64)
    eigenvalues = np.empty((*SPATIAL_SHAPE, 3), dtype=np.float64)
    kurtosis = np.empty(SPATIAL_SHAPE, dtype=np.float64)
    for index, coordinate in enumerate(np.ndindex(SPATIAL_SHAPE)):
        evals = np.array([0.0012, 0.0008, 0.0005]) * (1 + index / 50)
        k = 0.4 + index / 40
        dt = np.array([evals[0], 0, evals[1], 0, 0, evals[2]])
        kt = np.zeros(15)
        kt[:3] = k * evals**2 / evals.mean() ** 2
        kt[9:12] = k * np.array([evals[0] * evals[1], evals[0] * evals[2], evals[1] * evals[2]])
        kt[9:12] /= 3 * evals.mean() ** 2
        data[coordinate] = dki_signal(gtab, dt, kt, S0=1000 + 17 * index)
        eigenvalues[coordinate] = evals
        kurtosis[coordinate] = k
    if noisy:
        data *= np.exp(np.random.default_rng(3021).normal(0, 0.025, size=data.shape))
    mask = np.ones(SPATIAL_SHAPE, dtype=np.uint8)
    mask[0, 0, 0] = 0
    return {
        "data": data,
        "bvals": bvals,
        "bvecs": bvecs,
        "mask": mask,
        "eigenvalues": eigenvalues,
        "kurtosis": kurtosis,
    }


def direct_dipy_maps(data, bvals, bvecs, mask, method: str) -> dict[str, np.ndarray]:
    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=50)
    fit = DiffusionKurtosisModel(gtab, fit_method=method).fit(data, mask=np.asarray(mask, dtype=bool))
    return {
        name: np.asarray(
            getattr(fit, name)() if name in ("mk", "ak", "rk", "mkt", "rtk") else getattr(fit, name)
        )
        for name in METRICS
    }


def write_case(root: Path, case: dict[str, np.ndarray]) -> dict[str, Path]:
    inputs = root / "input"
    inputs.mkdir(parents=True, exist_ok=True)
    paths = {
        "dwi": inputs / "data.nii.gz",
        "bval": inputs / "bvals",
        "bvec": inputs / "bvecs",
        "mask": inputs / "nodif_brain_mask.nii.gz",
    }
    nib.save(nib.Nifti1Image(case["data"], AFFINE), paths["dwi"])
    nib.save(nib.Nifti1Image(case["mask"], AFFINE), paths["mask"])
    np.savetxt(paths["bval"], case["bvals"][None, :], fmt="%.12g")
    np.savetxt(paths["bvec"], case["bvecs"].T, fmt="%.12g")
    return paths
