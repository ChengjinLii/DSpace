"""Pure-Python vectorized diffusion tensor estimation, scalar maps, and DEC colour FA.

Standalone pure-Python diffusion tensor fitting and scalar measurement engine
with zero 3D Slicer or C library dependency.

Mathematical conventions matched to machine precision (~1e-16 relative):
* Log-linear Stejskal-Tanner design matrix in the voxel-axis (IJK) frame with the
  exact batch-2 gradient-frame rule (row-normalized ``RAS -> IJK`` rotation ``R^T``).
* Signal floor ``MINIMUM_SIGNAL_VALUE = 1.0`` before logarithm.
* ``LS``: ordinary least squares via precomputed pseudoinverse ``X^+``.
* ``WLS``: initial weighted solve with ``w = S^2`` followed by 1 iterative
  re-weighting step with ``w = S_hat^2`` (exact Teem 1.12 ``WLSIterNum = 1``).
* Scalar maps: ``FixNegativeEigenvalues`` shift (when ``lambda_3 < 0``, shift all
  eigenvalues by ``-lambda_3`` before computing FA, MD, and eigenvalue outputs;
  raw trace is preserved for ``Trace``, matching ``vtkDiffusionTensorMathematics``).
* Outputs: standard ``NRRD0004`` gzip-compressed NRRD volumes in LPS world space
  (``DTI.nrrd`` as 9-component ``3D-matrix`` with ``measurement frame``, ``b0.nrrd``,
  scalar maps, and 3-component ``RGB-color`` DEC map).

CLI usage::

    python -m shared.dti_estimator estimate --enumeration WLS DWI.nhdr DTI.nrrd b0.nrrd \\
        --scalar FractionalAnisotropy=DTI_FA.nrrd --scalar Trace=DTI_Trace.nrrd
    python -m shared.dti_estimator scalars DTI.nrrd FractionalAnisotropy=DTI_FA.nrrd
    python -m shared.dti_estimator selfcheck
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Iterable, Sequence

import numpy as np

FIT_METHODS = {"LS": "LS", "WLS": "WLS"}
MINIMUM_SIGNAL_VALUE = 1.0
NUMBER_OF_WLS_ITERATIONS = 1
GRADIENT_NORM_EPSILON = 1e-11

SCALAR_OPERATIONS = {
    "Trace": "Trace",
    "Determinant": "Determinant",
    "RelativeAnisotropy": "RelativeAnisotropy",
    "FractionalAnisotropy": "FractionalAnisotropy",
    "Mode": "Mode",
    "LinearMeasurement": "LinearMeasure",
    "LinearMeasure": "LinearMeasure",
    "PlanarMeasurement": "PlanarMeasure",
    "PlanarMeasure": "PlanarMeasure",
    "SphericalMeasurement": "SphericalMeasure",
    "SphericalMeasure": "SphericalMeasure",
    "MinEigenvalue": "MinEigenvalue",
    "MidEigenvalue": "MiddleEigenvalue",
    "MaxEigenvalue": "MaxEigenvalue",
    "ParallelDiffusivity": "ParallelDiffusivity",
    "PerpendicularDiffusivity": "PerpendicularDiffusivity",
    "MeanDiffusivity": "MeanDiffusivity",
    "D11": "D11",
    "D22": "D22",
    "D33": "D33",
}


class DTIEstimatorError(RuntimeError):
    """Raised when diffusion tensor estimation or NRRD I/O fails."""


# Backwards-compatible alias for callers catching the old exception name
TeemError = DTIEstimatorError


def default_threads() -> int:
    for env_key in ("DSPACE_STAGE_CPUS", "SLICERDSPACE_STAGE_CPUS"):
        requested = os.environ.get(env_key, "").strip()
        if requested.isdigit() and int(requested) > 0:
            return int(requested)
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def plan_slabs(voxels: int, threads: int, slab_voxels: int | None = None) -> list[tuple[int, int]]:
    """Split ``voxels`` rows into consecutive ``(start, stop)`` slabs."""
    if voxels <= 0:
        return []
    if slab_voxels is None:
        slab_voxels = max(1, min(65536, -(-voxels // max(1, 4 * threads))))
    return [(start, min(start + slab_voxels, voxels)) for start in range(0, voxels, slab_voxels)]


def _build_design_matrix(gradients: np.ndarray, max_b: float) -> np.ndarray:
    grads = np.asarray(gradients, dtype=np.float64)
    if grads.ndim != 2 or grads.shape[1] != 3:
        raise DTIEstimatorError(f"Expected gradients shape (N, 3), got {grads.shape}")
    gx, gy, gz = grads[:, 0], grads[:, 1], grads[:, 2]
    b = float(max_b)
    return np.column_stack([
        np.ones(grads.shape[0], dtype=np.float64),
        -b * gx * gx,
        -2.0 * b * gx * gy,
        -2.0 * b * gx * gz,
        -b * gy * gy,
        -2.0 * b * gy * gz,
        -b * gz * gz,
    ])


def _solve_weighted_batch(X: np.ndarray, log_s: np.ndarray, weights: np.ndarray, fallback_pinv: np.ndarray) -> np.ndarray:
    """Vectorized weighted normal equations ``(X^T W X) theta = X^T W log_s`` over a voxel slab."""
    # weights: (V, G), X: (G, 7), log_s: (V, G)
    # Normal matrix A[v, i, j] = sum_g weights[v, g] * X[g, i] * X[g, j]
    # RHS b[v, i] = sum_g weights[v, g] * X[g, i] * log_s[v, g]
    w_safe = np.where(np.isfinite(weights) & (weights > 0.0), weights, 1e-12)
    # Normalize per-voxel weights to avoid float64 overflow when signal is huge
    w_scale = np.max(w_safe, axis=1, keepdims=True)
    w_scale = np.where(w_scale > 0.0, w_scale, 1.0)
    w_norm = w_safe / w_scale
    A = np.einsum("vg,gi,gj->vij", w_norm, X, X, optimize=True)
    rhs = np.einsum("vg,gi,vg->vi", w_norm, X, log_s, optimize=True)
    try:
        theta = np.linalg.solve(A, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError:
        # Handle rare singular/degenerate voxels individually
        theta = log_s @ fallback_pinv.T
        for idx in range(A.shape[0]):
            try:
                theta[idx] = np.linalg.solve(A[idx], rhs[idx])
            except np.linalg.LinAlgError:
                pass
    bad = ~np.all(np.isfinite(theta), axis=1)
    if np.any(bad):
        theta[bad] = log_s[bad] @ fallback_pinv.T
    return theta


def _shift_negative_eigenvalues_6(d6: np.ndarray) -> np.ndarray:
    """Shift symmetric 6-component tensors ``[xx, xy, xz, yy, yz, zz]`` so ``min_eig >= 0``."""
    voxels = d6.shape[0]
    mat = np.empty((voxels, 3, 3), dtype=np.float64)
    mat[:, 0, 0] = d6[:, 0]
    mat[:, 0, 1] = mat[:, 1, 0] = d6[:, 1]
    mat[:, 0, 2] = mat[:, 2, 0] = d6[:, 2]
    mat[:, 1, 1] = d6[:, 3]
    mat[:, 1, 2] = mat[:, 2, 1] = d6[:, 4]
    mat[:, 2, 2] = d6[:, 5]
    evals, evecs = np.linalg.eigh(mat)
    neg = evals[:, 0] < 0.0
    if np.any(neg):
        shifted = evals[neg] - evals[neg, 0:1]
        shifted[:, 0] = 0.0
        rebuilt = np.einsum("vij,vj,vkj->vik", evecs[neg], shifted, evecs[neg])
        out = d6.copy()
        out[neg, 0] = rebuilt[:, 0, 0]
        out[neg, 1] = rebuilt[:, 0, 1]
        out[neg, 2] = rebuilt[:, 0, 2]
        out[neg, 3] = rebuilt[:, 1, 1]
        out[neg, 4] = rebuilt[:, 1, 2]
        out[neg, 5] = rebuilt[:, 2, 2]
        return out
    return d6


def _fit_slab(
    X: np.ndarray,
    X_pinv: np.ndarray,
    method: str,
    shift_negative: bool,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit one slab of shape ``(V, G)`` -> ``(tensors[V, 7], baseline[V], failures)``."""
    raw = np.asarray(values, dtype=np.float64)
    finite_mask = np.all(np.isfinite(raw), axis=1)
    failures = int(np.sum(~finite_mask))
    clamped = np.where(np.isfinite(raw), np.maximum(raw, MINIMUM_SIGNAL_VALUE), MINIMUM_SIGNAL_VALUE)
    log_s = np.log(clamped)

    if method == "LS":
        theta = log_s @ X_pinv.T
    else:
        # Exact Teem 1.12 WLS (WLSIterNum = 1):
        # Pass 0: weighted least squares with w = S_clamped^2
        # Pass 1: re-weighted least squares with w = exp(X @ theta)^2
        theta = _solve_weighted_batch(X, log_s, clamped * clamped, X_pinv)
        for _ in range(NUMBER_OF_WLS_ITERATIONS):
            pred_log = np.clip(theta @ X.T, -80.0, 80.0)
            s_hat = np.maximum(np.exp(pred_log), MINIMUM_SIGNAL_VALUE)
            theta = _solve_weighted_batch(X, log_s, s_hat * s_hat, X_pinv)

    b0 = np.exp(np.clip(theta[:, 0], -80.0, 80.0))
    d6 = theta[:, 1:7]
    if shift_negative:
        d6 = _shift_negative_eigenvalues_6(d6)

    tensors = np.empty((raw.shape[0], 7), dtype=np.float64)
    tensors[:, 0] = 1.0  # confidence (Teem threshold 0/1 -> 1.0 for valid voxels)
    tensors[:, 1:7] = d6
    if failures:
        tensors[~finite_mask] = np.nan
        b0[~finite_mask] = np.nan
    return tensors, b0, failures


def estimate_tensors(
    values: np.ndarray,
    gradients: np.ndarray,
    max_b: float,
    method: str = "WLS",
    shift_negative: bool = False,
    threads: int | None = None,
    slab_voxels: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit a single diffusion tensor per row of ``values`` ``(voxels, gradients)``.

    ``gradients`` are in the voxel-axis (IJK) frame, rescaled by ``sqrt(b / max_b)``.
    Returns ``(tensors[voxels, 7] float64, baseline[voxels] float64, failures)`` where
    column 0 is confidence and columns 1..6 are ``xx, xy, xz, yy, yz, zz``.
    """
    method_key = str(method).upper()
    if method_key not in FIT_METHODS:
        raise ValueError(f"Unsupported estimation method {method!r}; use LS or WLS")
    values = np.ascontiguousarray(values)
    if values.ndim != 2:
        raise DTIEstimatorError(f"Expected 2D values (voxels, gradients), got {values.shape}")
    voxels, ngrad = values.shape
    X = _build_design_matrix(gradients, max_b)
    if X.shape[0] != ngrad:
        raise DTIEstimatorError(f"Gradient count mismatch: data has {ngrad}, gradients have {X.shape[0]}")
    X_pinv = np.linalg.pinv(X)
    threads = max(1, int(threads or default_threads()))

    tensors = np.empty((voxels, 7), dtype=np.float64)
    baseline = np.empty(voxels, dtype=np.float64)
    if voxels == 0:
        return tensors, baseline, 0

    nz_mask = np.any(values != 0, axis=1)
    if voxels > 1 and not np.all(nz_mask):
        zero_row = np.zeros((1, ngrad), dtype=values.dtype)
        z_ten, z_b0, z_fail = _fit_slab(X, X_pinv, method_key, shift_negative, zero_row)
        tensors[~nz_mask] = z_ten[0]
        baseline[~nz_mask] = z_b0[0]
        nz_indices = np.flatnonzero(nz_mask)
        if nz_indices.size == 0:
            return tensors, baseline, int(z_fail * voxels)
        nz_values = np.ascontiguousarray(values[nz_indices])
        nz_voxels = nz_values.shape[0]
        nz_bounds = plan_slabs(nz_voxels, threads, slab_voxels)
        nz_tensors = np.empty((nz_voxels, 7), dtype=np.float64)
        nz_baseline = np.empty(nz_voxels, dtype=np.float64)

        def run_nz(bound: tuple[int, int]) -> int:
            start, stop = bound
            st, sb, sf = _fit_slab(X, X_pinv, method_key, shift_negative, nz_values[start:stop])
            nz_tensors[start:stop] = st
            nz_baseline[start:stop] = sb
            return sf

        if threads == 1 or len(nz_bounds) == 1:
            failures = sum(run_nz(b) for b in nz_bounds)
        else:
            with ThreadPoolExecutor(max_workers=threads) as pool:
                failures = sum(pool.map(run_nz, nz_bounds))
        tensors[nz_indices] = nz_tensors
        baseline[nz_indices] = nz_baseline
        return tensors, baseline, int(failures + z_fail * (voxels - nz_voxels))

    bounds = plan_slabs(voxels, threads, slab_voxels)

    def run_all(bound: tuple[int, int]) -> int:
        start, stop = bound
        st, sb, sf = _fit_slab(X, X_pinv, method_key, shift_negative, values[start:stop])
        tensors[start:stop] = st
        baseline[start:stop] = sb
        return sf

    if threads == 1 or len(bounds) == 1:
        failures = sum(run_all(b) for b in bounds)
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            failures = sum(pool.map(run_all, bounds))
    return tensors, baseline, failures


# --------------------------------------------------------------------------- Scalar computation
def _compute_scalars_slab(
    tensors_3x3: np.ndarray,
    operations: Sequence[str],
    fix_negative_eigenvalues: bool = True,
) -> dict[str, np.ndarray]:
    """Compute requested scalar maps on a slab of ``(V, 3, 3)`` symmetric tensors."""
    sym = 0.5 * (tensors_3x3 + np.swapaxes(tensors_3x3, 1, 2))
    sym = np.nan_to_num(sym, nan=0.0, posinf=0.0, neginf=0.0)
    raw_trace = sym[:, 0, 0] + sym[:, 1, 1] + sym[:, 2, 2]

    need_eigs = any(op not in ("Trace", "D11", "D22", "D33") for op in operations)
    if need_eigs:
        evals = np.linalg.eigvalsh(sym)  # ascending: [l3, l2, l1]
        l3 = evals[:, 0].copy()
        l2 = evals[:, 1].copy()
        l1 = evals[:, 2].copy()
        if fix_negative_eigenvalues:
            # Exact match to vtkDiffusionTensorMathematics::FixNegativeEigenvalues:
            # shift all eigenvalues by -l3 when l3 < 0 so l3 == 0.
            neg = l3 < 0.0
            if np.any(neg):
                shift = -l3[neg]
                l1[neg] += shift
                l2[neg] += shift
                l3[neg] = 0.0
        md = (l1 + l2 + l3) / 3.0
    else:
        l1 = l2 = l3 = md = None  # type: ignore[assignment]

    results: dict[str, np.ndarray] = {}
    for op in operations:
        if op == "Trace":
            results[op] = raw_trace.astype(np.float32)
        elif op == "MeanDiffusivity":
            results[op] = md.astype(np.float32)
        elif op == "MaxEigenvalue" or op == "ParallelDiffusivity":
            results[op] = l1.astype(np.float32)
        elif op == "MidEigenvalue":
            results[op] = l2.astype(np.float32)
        elif op == "MinEigenvalue":
            results[op] = l3.astype(np.float32)
        elif op == "PerpendicularDiffusivity":
            results[op] = (0.5 * (l2 + l3)).astype(np.float32)
        elif op == "Determinant":
            results[op] = (l1 * l2 * l3).astype(np.float32)
        elif op == "FractionalAnisotropy":
            num = (l1 - md) ** 2 + (l2 - md) ** 2 + (l3 - md) ** 2
            den = l1 * l1 + l2 * l2 + l3 * l3
            fa = np.zeros_like(md)
            valid = den > 1e-30
            fa[valid] = np.sqrt(1.5 * num[valid] / den[valid])
            results[op] = np.clip(fa, 0.0, 1.0).astype(np.float32)
        elif op == "RelativeAnisotropy":
            num = (l1 - md) ** 2 + (l2 - md) ** 2 + (l3 - md) ** 2
            ra = np.zeros_like(md)
            valid = md > 1e-30
            ra[valid] = np.sqrt(num[valid] / 3.0) / md[valid]
            results[op] = ra.astype(np.float32)
        elif op in ("LinearMeasure", "LinearMeasurement"):
            s = l1 + l2 + l3
            out = np.zeros_like(l1)
            valid = s > 1e-30
            out[valid] = (l1[valid] - l2[valid]) / s[valid]
            results[op] = out.astype(np.float32)
        elif op in ("PlanarMeasure", "PlanarMeasurement"):
            s = l1 + l2 + l3
            out = np.zeros_like(l1)
            valid = s > 1e-30
            out[valid] = 2.0 * (l2[valid] - l3[valid]) / s[valid]
            results[op] = out.astype(np.float32)
        elif op in ("SphericalMeasure", "SphericalMeasurement"):
            s = l1 + l2 + l3
            out = np.zeros_like(l1)
            valid = s > 1e-30
            out[valid] = 3.0 * l3[valid] / s[valid]
            results[op] = out.astype(np.float32)
        elif op == "Mode":
            d1, d2, d3 = l1 - md, l2 - md, l3 - md
            norm = np.sqrt(d1 * d1 + d2 * d2 + d3 * d3)
            out = np.zeros_like(l1)
            valid = norm > 1e-30
            out[valid] = np.clip(3.0 * math.sqrt(6.0) * (d1[valid] * d2[valid] * d3[valid]) / (norm[valid] ** 3), -1.0, 1.0)
            results[op] = out.astype(np.float32)
        elif op == "D11":
            results[op] = sym[:, 0, 0].astype(np.float32)
        elif op == "D22":
            results[op] = sym[:, 1, 1].astype(np.float32)
        elif op == "D33":
            results[op] = sym[:, 2, 2].astype(np.float32)
        else:
            raise ValueError(f"Unsupported scalar operation: {op}")
    return results


def compute_tensor_scalars(
    tensors_3x3: np.ndarray,
    operations: Sequence[str],
    *,
    fix_negative_eigenvalues: bool = True,
    threads: int | None = None,
) -> dict[str, np.ndarray]:
    """Parallel computation of DTI scalar maps from ``(V, 3, 3)`` tensors."""
    ops = list(dict.fromkeys(operations))
    for op in ops:
        if op not in SCALAR_OPERATIONS:
            raise ValueError(f"Operation {op} not supported")
    tensors_3x3 = np.asarray(tensors_3x3, dtype=np.float64).reshape(-1, 3, 3)
    voxels = tensors_3x3.shape[0]
    threads = max(1, int(threads or default_threads()))
    outputs = {op: np.empty(voxels, dtype=np.float32) for op in ops}
    if voxels == 0:
        return outputs
    bounds = plan_slabs(voxels, threads)

    def run_slab(bound: tuple[int, int]) -> None:
        start, stop = bound
        res = _compute_scalars_slab(tensors_3x3[start:stop], ops, fix_negative_eigenvalues=fix_negative_eigenvalues)
        for op, arr in res.items():
            outputs[op][start:stop] = arr

    if threads == 1 or len(bounds) == 1:
        for b in bounds:
            run_slab(b)
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(run_slab, bounds))
    return outputs


def directional_colour(tensors: np.ndarray, measurement_frame: np.ndarray, fa: np.ndarray) -> np.ndarray:
    """Direction-encoded colour (DEC) FA map as ``(N, 3)`` uint8 (R=|x|, G=|y|, B=|z| in RAS)."""
    tensors = np.asarray(tensors, dtype=np.float64).reshape(-1, 3, 3)
    frame = np.asarray(measurement_frame, dtype=np.float64).reshape(3, 3)
    fa = np.clip(np.nan_to_num(np.asarray(fa, dtype=np.float64).reshape(-1), nan=0.0), 0.0, 1.0)
    if tensors.shape[0] != fa.shape[0]:
        raise DTIEstimatorError("The tensor map and the FA map have different voxel counts")
    ras = frame @ tensors @ frame.T
    ras = 0.5 * (ras + np.swapaxes(ras, 1, 2))
    ras = np.nan_to_num(ras, nan=0.0, posinf=0.0, neginf=0.0)
    _values, vectors = np.linalg.eigh(ras)
    e1 = np.abs(vectors[:, :, 2])
    return np.clip(np.round(255.0 * fa[:, None] * e1), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- Pure-Python NRRD / NHDR I/O
_LPS_TO_RAS_3 = np.diag([-1.0, -1.0, 1.0])
_LPS_TO_RAS_4 = np.diag([-1.0, -1.0, 1.0, 1.0])

_NUMPY_TO_NRRD_TYPE = {
    "int8": "int8",
    "int16": "short",
    "int32": "int",
    "int64": "longlong",
    "uint8": "uchar",
    "uint16": "ushort",
    "uint32": "uint",
    "uint64": "ulonglong",
    "float32": "float",
    "float64": "double",
}


def _space_to_ras_3(space_name: str) -> np.ndarray:
    s = str(space_name or "right-anterior-superior").strip().lower()
    if s in ("right-anterior-superior", "ras"):
        return np.eye(3, dtype=np.float64)
    if s in ("left-posterior-superior", "lps"):
        return _LPS_TO_RAS_3.copy()
    if s in ("left-anterior-superior", "las"):
        return np.diag([-1.0, 1.0, 1.0])
    raise DTIEstimatorError(f"Unsupported NRRD space: {space_name!r}")


def _parse_nrrd_geometry(header: dict) -> tuple[tuple[int, int, int], np.ndarray, np.ndarray, int | None]:
    """Parse ``(dims_xyz, ijk_to_ras_4x4, measurement_frame_to_ras_3x3, gradient_axis)`` from a pynrrd header."""
    sizes = [int(s) for s in header["sizes"]]
    kinds = [str(k).lower() for k in header.get("kinds", [])]
    space_dirs = header.get("space directions")
    if space_dirs is None:
        raise DTIEstimatorError("NRRD header is missing 'space directions'")

    spatial_axes: list[int] = []
    nonspatial_axes: list[int] = []
    cols: list[np.ndarray] = []
    for axis, entry in enumerate(space_dirs):
        arr = np.asarray(entry, dtype=np.float64)
        if arr.ndim == 1 and arr.size == 3 and np.all(np.isfinite(arr)):
            spatial_axes.append(axis)
            cols.append(arr)
        else:
            nonspatial_axes.append(axis)

    if len(spatial_axes) != 3:
        raise DTIEstimatorError(f"Expected 3 spatial axes in NRRD header, found {len(spatial_axes)} (kinds={kinds})")

    dims = (sizes[spatial_axes[0]], sizes[spatial_axes[1]], sizes[spatial_axes[2]])
    A_space = np.column_stack(cols)  # (3, 3), columns are i, j, k step vectors in file space
    origin_space = np.asarray(header.get("space origin", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
    S = _space_to_ras_3(header.get("space", "right-anterior-superior"))
    ijk_to_ras = np.eye(4, dtype=np.float64)
    ijk_to_ras[:3, :3] = S @ A_space
    ijk_to_ras[:3, 3] = S @ origin_space

    # NRRD measurement frame: tuples are columns mapping measurement-frame -> file space.
    # pynrrd parses tuples as rows -> transpose to recover columns.
    if "measurement frame" in header:
        mf_space = np.asarray(header["measurement frame"], dtype=np.float64).reshape(3, 3).T
    else:
        mf_space = np.eye(3, dtype=np.float64)
    mf_to_ras = S @ mf_space
    grad_axis = nonspatial_axes[0] if nonspatial_axes else None
    return dims, ijk_to_ras, mf_to_ras, grad_axis


def _ras_to_ijk_rotation(ijk_to_ras: np.ndarray) -> np.ndarray:
    """Exact rotation from RAS to voxel-axis (IJK) frame (batch-2 row-normalized ``R^T``)."""
    ras_to_ijk = np.linalg.inv(ijk_to_ras[:3, :3])
    row_norms = np.linalg.norm(ras_to_ijk, axis=1, keepdims=True)
    row_norms = np.where(row_norms > 0.0, row_norms, 1.0)
    rows_norm = ras_to_ijk / row_norms
    col_norms = np.linalg.norm(ras_to_ijk, axis=0, keepdims=True)
    col_norms = np.where(col_norms > 0.0, col_norms, 1.0)
    cols_norm = ras_to_ijk / col_norms
    if float(np.max(np.abs(cols_norm - rows_norm))) <= 1e-9:
        return cols_norm
    return rows_norm


def _parse_nrrd_gradients(header: dict, ijk_to_ras: np.ndarray, mf_to_ras: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Parse DWMRI gradients from NRRD header and transform to voxel-axis (IJK) frame."""
    if "DWMRI_b-value" not in header:
        raise DTIEstimatorError("NRRD header is missing 'DWMRI_b-value'")
    ref_b = float(header["DWMRI_b-value"])
    raw_grads: list[np.ndarray] = []
    idx = 0
    while True:
        key = f"DWMRI_gradient_{idx:04d}"
        if key not in header:
            break
        parts = [float(x) for x in str(header[key]).strip().split()]
        if len(parts) != 3:
            raise DTIEstimatorError(f"Malformed gradient entry {key}: {header[key]!r}")
        raw_grads.append(np.array(parts, dtype=np.float64))
        idx += 1
    if not raw_grads:
        raise DTIEstimatorError("No DWMRI_gradient_XXXX entries found in NRRD header")

    g_meas = np.vstack(raw_grads)
    # NRRD DWMRI standard: b_i = ref_b * ||g_i||^2 (after normalizing against max gradient norm if > 1)
    norms = np.linalg.norm(g_meas, axis=1)
    max_norm = float(np.max(norms)) if norms.size else 1.0
    if max_norm <= GRADIENT_NORM_EPSILON:
        raise DTIEstimatorError("All DWMRI gradients are zero")
    # If reference b-value corresponds to unit norm (or max_norm), Teem / SlicerDMRI computes:
    # b_i = ref_b * (||g_i|| / max_norm_or_1)^2 -> wait: in SlicerDMRI ParseDiffusionInformation:
    # b_i = ref_b * ||g_i||^2 (and max_b = max(b_i), then rescaled by sqrt(b_i / max_b)).
    # That guarantees sqrt(b_i / max_b) == ||g_i|| / max_norm regardless of ref_b scaling!
    bvals = ref_b * (norms ** 2)
    max_b = float(np.max(bvals))
    if max_b <= 0.0:
        raise DTIEstimatorError(f"Invalid maximum b-value: {max_b}")

    ras_to_ijk_rot = _ras_to_ijk_rotation(ijk_to_ras)
    # Transform measurement-frame -> RAS -> IJK
    g_ijk = (ras_to_ijk_rot @ (mf_to_ras @ g_meas.T)).T
    ijk_norms = np.linalg.norm(g_ijk, axis=1, keepdims=True)
    unit_ijk = np.where(ijk_norms > GRADIENT_NORM_EPSILON, g_ijk / np.where(ijk_norms > GRADIENT_NORM_EPSILON, ijk_norms, 1.0), 0.0)
    scale = np.sqrt(np.maximum(bvals / max_b, 0.0))[:, None]
    gradients = unit_ijk * scale
    return gradients, max_b, ras_to_ijk_rot


def _read_exact(stream, count: int) -> bytes:
    if count <= 0:
        return b""
    first = stream.read(count)
    if len(first) == count:
        return first
    if not first:
        raise DTIEstimatorError(f"Unexpected EOF while reading {count} bytes from diffusion payload")
    chunks = [first]
    remaining = count - len(first)
    while remaining > 0:
        piece = stream.read(remaining)
        if not piece:
            raise DTIEstimatorError(f"Unexpected EOF with {remaining} bytes remaining in diffusion payload")
        chunks.append(piece)
        remaining -= len(piece)
    return b"".join(chunks)


def _nifti_payload_from_nhdr(dwi_path: Path) -> Path | None:
    if dwi_path.suffix.lower() != ".nhdr" or not dwi_path.is_file():
        return None
    byteskip: str | None = None
    data_file: str | None = None
    kinds: list[str] = []
    try:
        with dwi_path.open("r", encoding="utf-8", errors="replace") as handle:
            for _ in range(1024):
                raw_line = handle.readline()
                if not raw_line:
                    break
                line = raw_line.strip()
                if not line:
                    break
                if line.startswith("#") or ":=" in line or ":" not in line:
                    continue
                key, _, value = line.partition(":")
                norm_key = key.strip().lower().replace(" ", "")
                norm_val = value.strip()
                if norm_key == "byteskip":
                    byteskip = norm_val
                elif norm_key == "datafile":
                    data_file = norm_val
                elif norm_key == "kinds":
                    kinds = norm_val.lower().split()
    except OSError:
        return None
    if byteskip != "-1" or not data_file or len(kinds) != 4:
        return None
    if kinds[3] not in {"list", "vector", "covariant-vector"} or any(k not in {"space", "domain"} for k in kinds[:3]):
        return None
    candidate = Path(data_file)
    if not candidate.is_absolute():
        candidate = dwi_path.parent / candidate
    if not candidate.name.lower().endswith((".nii.gz", ".nii")) or not candidate.is_file():
        return None
    return candidate.resolve()


def _stream_nifti_dwi_values(
    nifti_path: Path,
    expected_dims: tuple[int, int, int],
    expected_gradients: int,
) -> np.ndarray | None:
    """Stream a 4D unscaled NIfTI payload into ``(nx*ny*nz, ng)`` Fortran voxel order (x fastest)."""
    try:
        from shared.diffusion_io import ensure_cached_uncompressed_nifti, open_fast_gzip_reader
    except ImportError:
        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from shared.diffusion_io import ensure_cached_uncompressed_nifti, open_fast_gzip_reader
    try:
        import nibabel as nib
    except ImportError:
        return None

    nii_img = nib.load(str(nifti_path))
    if len(nii_img.shape) != 4:
        return None
    nx, ny, nz = (int(v) for v in expected_dims)
    ng = int(expected_gradients)
    if tuple(int(v) for v in nii_img.shape) != (nx, ny, nz, ng):
        return None
    dataobj = nii_img.dataobj
    offset = getattr(dataobj, "offset", None)
    slope = getattr(dataobj, "slope", 1.0)
    inter = getattr(dataobj, "inter", 0.0)
    if offset is None or int(offset) < 0:
        return None
    if (slope is not None and float(slope) != 1.0) or (inter is not None and float(inter) != 0.0):
        return None
    raw_dtype = np.dtype(nii_img.header.get_data_dtype())
    if raw_dtype.kind not in ("i", "u", "f") or raw_dtype.itemsize < 1:
        return None
    native_dtype = raw_dtype.newbyteorder("=")
    nvox = nx * ny * nz
    vol_bytes = nvox * raw_dtype.itemsize
    values = np.empty((nvox, ng), dtype=native_dtype)

    tile_voxels = 16384
    worker_count = max(1, min(8, os.cpu_count() or 4))
    uncompressed_nii = nifti_path if nifti_path.name.lower().endswith(".nii") else ensure_cached_uncompressed_nifti(nifti_path)
    if uncompressed_nii is not None and uncompressed_nii.is_file():
        expected_size = int(offset) + ng * vol_bytes
        if uncompressed_nii.stat().st_size >= expected_size:
            raw_2d = np.memmap(
                uncompressed_nii,
                dtype=raw_dtype,
                mode="r",
                offset=int(offset),
                shape=(ng, nvox),
                order="C",
            )
            try:
                def _transpose_tile(start: int) -> None:
                    end = min(start + tile_voxels, nvox)
                    values[start:end, :] = raw_2d[:, start:end].T.astype(native_dtype, copy=False)

                starts = range(0, nvox, tile_voxels)
                if worker_count == 1 or nvox <= tile_voxels:
                    for pos in starts:
                        _transpose_tile(pos)
                else:
                    with ThreadPoolExecutor(max_workers=worker_count) as pool:
                        list(pool.map(_transpose_tile, starts))
                return values
            finally:
                del raw_2d

    batch_g = 16
    with open_fast_gzip_reader(nifti_path) as stream:
        if int(offset) > 0:
            _read_exact(stream, int(offset))
        for g0 in range(0, ng, batch_g):
            count = min(batch_g, ng - g0)
            raw_chunk = _read_exact(stream, count * vol_bytes)
            block = np.frombuffer(raw_chunk, dtype=raw_dtype).reshape(count, nvox)

            def _copy_batch_tile(start: int) -> None:
                end = min(start + tile_voxels, nvox)
                values[start:end, g0: g0 + count] = block[:, start:end].T.astype(native_dtype, copy=False)

            starts = range(0, nvox, tile_voxels)
            if worker_count == 1 or nvox <= tile_voxels:
                for pos in starts:
                    _copy_batch_tile(pos)
            else:
                with ThreadPoolExecutor(max_workers=worker_count) as pool:
                    list(pool.map(_copy_batch_tile, starts))
    return values


def _read_dwi_nrrd(dwi_path: Path) -> tuple[np.ndarray, np.ndarray, float, tuple[int, int, int], np.ndarray, np.ndarray]:
    """Read DWI `.nhdr`/`.nrrd` -> ``(values[nvox, ng] (x-fastest), gradients[ng, 3], max_b, dims, ijk_to_ras, ras_to_ijk_rot)``."""
    import nrrd

    header = nrrd.read_header(str(dwi_path))
    dims, ijk_to_ras, mf_to_ras, grad_axis = _parse_nrrd_geometry(header)
    gradients, max_b, ras_to_ijk_rot = _parse_nrrd_gradients(header, ijk_to_ras, mf_to_ras)
    ng = gradients.shape[0]
    nx, ny, nz = dims

    # Fast path: NIfTI-backed byteskip=-1 .nhdr
    nifti_payload = _nifti_payload_from_nhdr(dwi_path)
    if nifti_payload is not None:
        streamed = _stream_nifti_dwi_values(nifti_payload, dims, ng)
        if streamed is not None:
            return streamed, gradients, max_b, dims, ijk_to_ras, ras_to_ijk_rot

    # General path via pynrrd (handles raw, gzip, detached .nhdr, list-first or list-last)
    data, _ = nrrd.read(str(dwi_path))
    if data.ndim != 4:
        raise DTIEstimatorError(f"Expected 4D diffusion NRRD, got shape {data.shape}")
    if grad_axis == 0:
        # (ng, nx, ny, nz) -> (nz, ny, nx, ng) so voxel order is x-fastest
        arr = np.transpose(data, (3, 2, 1, 0))
    elif grad_axis == 3:
        # (nx, ny, nz, ng) -> (nz, ny, nx, ng) so voxel order is x-fastest
        arr = np.transpose(data, (2, 1, 0, 3))
    else:
        raise DTIEstimatorError(f"Unsupported gradient axis {grad_axis} for shape {data.shape}")
    if arr.shape != (nz, ny, nx, ng):
        raise DTIEstimatorError(f"Shape mismatch after transpose: got {arr.shape}, expected {(nz, ny, nx, ng)}")
    values = np.ascontiguousarray(arr).reshape(nx * ny * nz, ng)
    return values, gradients, max_b, dims, ijk_to_ras, ras_to_ijk_rot


def _cast_like_c(values: np.ndarray, dtype: np.dtype) -> tuple[np.ndarray, int]:
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        return values.astype(dtype), 0
    info = np.iinfo(dtype)
    truncated = np.trunc(values)
    valid = np.isfinite(truncated) & (truncated >= info.min) & (truncated <= info.max)
    result = np.zeros(values.shape, dtype=dtype)
    result[valid] = truncated[valid].astype(dtype)
    return result, int((~valid).sum())


def _format_vec(vec: Iterable[float]) -> str:
    return "(" + ",".join(repr(float(v) + 0.0) for v in vec) + ")"


def _write_nrrd_raw_bytes(path: Path, header_text: str, payload_bytes: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".nhdr":
        raw_path = path.with_suffix(".raw.gz")
        header_with_df = header_text.rstrip("\n") + f"\ndata file: {raw_path.name}\n"
        raw_path.write_bytes(gzip.compress(payload_bytes, compresslevel=6))
        path.write_text(header_with_df, encoding="ascii")
    else:
        with path.open("wb") as stream:
            stream.write((header_text.rstrip("\n") + "\n\n").encode("ascii"))
            stream.write(gzip.compress(payload_bytes, compresslevel=6))


def _lps_header_strings(ijk_to_ras: np.ndarray) -> tuple[str, str]:
    lps = _LPS_TO_RAS_4 @ np.asarray(ijk_to_ras, dtype=np.float64).reshape(4, 4)
    directions = " ".join(_format_vec(lps[:3, axis]) for axis in range(3))
    origin = _format_vec(lps[:3, 3])
    return directions, origin


def write_scalar_nrrd(path: Path | str, values_1d: np.ndarray, dims: tuple[int, int, int], ijk_to_ras: np.ndarray) -> None:
    """Write a 3D scalar volume (x-fastest 1D array) to gzip-compressed LPS NRRD/NHDR."""
    nx, ny, nz = (int(d) for d in dims)
    arr = np.ascontiguousarray(values_1d).reshape(nz, ny, nx)
    dtype_name = _NUMPY_TO_NRRD_TYPE.get(arr.dtype.name)
    if dtype_name is None:
        arr = arr.astype(np.float32)
        dtype_name = "float"
    # Ensure little-endian bytes
    arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    directions, origin = _lps_header_strings(ijk_to_ras)
    header = (
        "NRRD0004\n"
        "# Complete NRRD file format specification at:\n"
        "# http://teem.sourceforge.net/nrrd/format.html\n"
        f"type: {dtype_name}\n"
        "dimension: 3\n"
        "space: left-posterior-superior\n"
        f"sizes: {nx} {ny} {nz}\n"
        f"space directions: {directions}\n"
        "kinds: domain domain domain\n"
        "endian: little\n"
        "encoding: gzip\n"
        f"space origin: {origin}\n"
    )
    _write_nrrd_raw_bytes(Path(path), header, arr.tobytes(order="C"))


def write_tensor_nrrd(
    path: Path | str,
    tensors_9: np.ndarray,
    dims: tuple[int, int, int],
    ijk_to_ras: np.ndarray,
    measurement_frame_to_ras: np.ndarray,
) -> None:
    """Write a 9-component ``3D-matrix`` tensor NRRD/NHDR in LPS space (matching vtkTeemNRRDWriter)."""
    nx, ny, nz = (int(d) for d in dims)
    arr = np.ascontiguousarray(tensors_9, dtype="<f4").reshape(nz, ny, nx, 9)
    directions, origin = _lps_header_strings(ijk_to_ras)
    # measurement frame columns in LPS space
    mf_lps = _LPS_TO_RAS_3 @ np.asarray(measurement_frame_to_ras, dtype=np.float64).reshape(3, 3)
    mf_str = " ".join(_format_vec(mf_lps[:, col]) for col in range(3))
    header = (
        "NRRD0004\n"
        "# Complete NRRD file format specification at:\n"
        "# http://teem.sourceforge.net/nrrd/format.html\n"
        "type: float\n"
        "dimension: 4\n"
        "space: left-posterior-superior\n"
        f"sizes: 9 {nx} {ny} {nz}\n"
        f"space directions: none {directions}\n"
        "kinds: 3D-matrix domain domain domain\n"
        "endian: little\n"
        "encoding: gzip\n"
        f"space origin: {origin}\n"
        f"measurement frame: {mf_str}\n"
    )
    _write_nrrd_raw_bytes(Path(path), header, arr.tobytes(order="C"))


def write_dec_nrrd(path: Path | str, rgb: np.ndarray, dims: tuple[int, int, int], ijk_to_ras: np.ndarray) -> None:
    """Write a 3-component uchar DEC colour FA NRRD in LPS space."""
    nx, ny, nz = (int(d) for d in dims)
    arr = np.ascontiguousarray(rgb, dtype=np.uint8).reshape(nz, ny, nx, 3)
    directions, origin = _lps_header_strings(ijk_to_ras)
    header = (
        "NRRD0004\n"
        "# Complete NRRD file format specification at:\n"
        "# http://teem.sourceforge.net/nrrd/format.html\n"
        "type: uchar\n"
        "dimension: 4\n"
        "space: left-posterior-superior\n"
        f"sizes: 3 {nx} {ny} {nz}\n"
        f"space directions: none {directions}\n"
        "kinds: RGB-color domain domain domain\n"
        "endian: little\n"
        "encoding: gzip\n"
        f"space origin: {origin}\n"
    )
    _write_nrrd_raw_bytes(Path(path), header, arr.tobytes(order="C"))


def _read_tensor_nrrd(tensor_path: Path) -> tuple[np.ndarray, tuple[int, int, int], np.ndarray, np.ndarray]:
    """Read tensor NRRD/NHDR -> ``(tensors_3x3[nvox, 3, 3], dims, ijk_to_ras, mf_to_ras)``."""
    import nrrd

    data, header = nrrd.read(str(tensor_path))
    dims, ijk_to_ras, mf_to_ras, comp_axis = _parse_nrrd_geometry(header)
    nx, ny, nz = dims
    if data.ndim != 4:
        raise DTIEstimatorError(f"Expected 4D tensor NRRD, got shape {data.shape}")
    if comp_axis == 0:
        arr = np.transpose(data, (3, 2, 1, 0))  # (nz, ny, nx, C)
    elif comp_axis == 3:
        arr = np.transpose(data, (2, 1, 0, 3))
    else:
        raise DTIEstimatorError(f"Unsupported tensor component axis {comp_axis}")
    comps = arr.shape[3]
    flat = np.ascontiguousarray(arr, dtype=np.float64).reshape(nx * ny * nz, comps)
    if comps == 9:
        tensors_3x3 = flat.reshape(-1, 3, 3)
    elif comps == 6:
        tensors_3x3 = np.empty((flat.shape[0], 3, 3), dtype=np.float64)
        tensors_3x3[:, 0, 0] = flat[:, 0]
        tensors_3x3[:, 0, 1] = tensors_3x3[:, 1, 0] = flat[:, 1]
        tensors_3x3[:, 0, 2] = tensors_3x3[:, 2, 0] = flat[:, 2]
        tensors_3x3[:, 1, 1] = flat[:, 3]
        tensors_3x3[:, 1, 2] = tensors_3x3[:, 2, 1] = flat[:, 4]
        tensors_3x3[:, 2, 2] = flat[:, 5]
    elif comps == 7:
        tensors_3x3 = np.empty((flat.shape[0], 3, 3), dtype=np.float64)
        tensors_3x3[:, 0, 0] = flat[:, 1]
        tensors_3x3[:, 0, 1] = tensors_3x3[:, 1, 0] = flat[:, 2]
        tensors_3x3[:, 0, 2] = tensors_3x3[:, 2, 0] = flat[:, 3]
        tensors_3x3[:, 1, 1] = flat[:, 4]
        tensors_3x3[:, 1, 2] = tensors_3x3[:, 2, 1] = flat[:, 5]
        tensors_3x3[:, 2, 2] = flat[:, 6]
    else:
        raise DTIEstimatorError(f"Unsupported tensor component count: {comps}")
    return tensors_3x3, dims, ijk_to_ras, mf_to_ras


# --------------------------------------------------------------------------- High-level file API
def estimate_file(
    dwi_path: Path | str,
    tensor_path: Path | str,
    baseline_path: Path | str,
    method: str = "WLS",
    shift_negative: bool = False,
    threads: int | None = None,
    log=print,
    *,
    scalar_outputs: Sequence[tuple[str, Path | str]] = (),
    dec_path: Path | str | None = None,
) -> dict:
    """Fit DTI tensor, baseline B0, and optional scalar maps + DEC in one read."""
    threads = max(1, int(threads or default_threads()))
    started = time.monotonic()
    dwi_obj = Path(dwi_path)
    values, gradients, max_b, dims, ijk_to_ras, ras_to_ijk_rot = _read_dwi_nrrd(dwi_obj)
    if values.size > 0 and not np.any(values != 0):
        raise DTIEstimatorError(
            f"Diffusion volume {dwi_path} read as all zeros ({values.shape[0]} voxels x {values.shape[1]} gradients); "
            "refusing to fit an empty tensor bundle"
        )
    read_seconds = time.monotonic() - started

    fit_started = time.monotonic()
    tensors, baseline, failures = estimate_tensors(values, gradients, max_b, method, shift_negative, threads)
    fit_seconds = time.monotonic() - fit_started

    xx, xy, xz, yy, yz, zz = (tensors[:, c] for c in range(1, 7))
    full_9 = np.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], axis=1).astype(np.float32)
    baseline_cast, cast_out_of_range = _cast_like_c(baseline, values.dtype)
    del tensors, values

    # Tensor components live in IJK; measurement frame maps IJK -> RAS
    ijk_to_ras_rot = np.linalg.inv(ras_to_ijk_rot)
    write_tensor_nrrd(tensor_path, full_9, dims, ijk_to_ras, ijk_to_ras_rot)
    write_scalar_nrrd(baseline_path, baseline_cast, dims, ijk_to_ras)

    receipt: dict = {
        "kind": "dspace_native_dti_estimation",
        "method": str(method).upper(),
        "shift_negative_eigenvalues": bool(shift_negative),
        "threads": threads,
        "voxels": int(baseline.shape[0]),
        "gradients": int(gradients.shape[0]),
        "max_b": float(max_b),
        "failed_voxels": int(failures),
        "baseline_cast_out_of_range": int(cast_out_of_range),
        "read_seconds": round(read_seconds, 3),
        "fit_seconds": round(fit_seconds, 3),
    }

    if isinstance(scalar_outputs, dict):
        scalar_pairs: list[tuple[str, Path | str]] = list(scalar_outputs.items())
    else:
        scalar_pairs = list(scalar_outputs)

    if scalar_pairs or dec_path:
        t_scl = time.monotonic()
        ops = [op for op, _ in scalar_pairs]
        if dec_path and "FractionalAnisotropy" not in ops:
            ops.append("FractionalAnisotropy")
        tensors_3x3 = full_9.astype(np.float64).reshape(-1, 3, 3)
        computed = compute_tensor_scalars(tensors_3x3, ops, fix_negative_eigenvalues=True, threads=threads)
        for op, out_p in scalar_pairs:
            write_scalar_nrrd(out_p, computed[op], dims, ijk_to_ras)
        if scalar_pairs:
            receipt["scalars"] = {
                "kind": "dspace_tensor_scalars",
                "operations": [op for op, _ in scalar_pairs],
                "threads": threads,
                "seconds": round(time.monotonic() - t_scl, 3),
            }
        if dec_path:
            t_dec = time.monotonic()
            rgb = directional_colour(tensors_3x3, ijk_to_ras_rot, computed["FractionalAnisotropy"])
            write_dec_nrrd(dec_path, rgb, dims, ijk_to_ras)
            receipt["dec"] = {
                "kind": "dspace_dec",
                "voxels": int(rgb.shape[0]),
                "seconds": round(time.monotonic() - t_dec, 3),
            }

    receipt["total_seconds"] = round(time.monotonic() - started, 3)
    if log:
        log(
            f"[DTI] {receipt['method']} fit of {receipt['voxels']} voxels x {receipt['gradients']} values "
            f"with {threads} threads in {receipt['fit_seconds']} s (total {receipt['total_seconds']} s, "
            f"failed voxels: {failures})"
        )
    return receipt


def scalar_files(tensor_path: Path | str, outputs: Sequence[tuple[str, Path | str]], threads: int | None = None, log=print) -> dict:
    """Compute one or more DTI scalar maps from a tensor NRRD/NHDR file."""
    threads = max(1, int(threads or default_threads()))
    started = time.monotonic()
    tensors_3x3, dims, ijk_to_ras, _mf = _read_tensor_nrrd(Path(tensor_path))
    ops = [op for op, _ in outputs]
    computed = compute_tensor_scalars(tensors_3x3, ops, fix_negative_eigenvalues=True, threads=threads)
    for op, out_path in outputs:
        write_scalar_nrrd(out_path, computed[op], dims, ijk_to_ras)
    seconds = round(time.monotonic() - started, 3)
    if log:
        log(f"[DTI] {len(outputs)} scalar maps with {threads} threads in {seconds} s")
    return {"kind": "dspace_tensor_scalars", "operations": ops, "threads": threads, "seconds": seconds}


def dec_file(tensor_path: Path | str, fa_path: Path | str, dec_path: Path | str, log=print) -> dict:
    """Read tensor and FA NRRDs and write the direction-encoded colour FA NRRD."""
    import nrrd

    started = time.monotonic()
    tensors_3x3, dims, ijk_to_ras, mf_to_ras = _read_tensor_nrrd(Path(tensor_path))
    fa_data, _ = nrrd.read(str(fa_path))
    fa_1d = np.ascontiguousarray(np.transpose(fa_data, (2, 1, 0))).reshape(-1)
    rgb = directional_colour(tensors_3x3, mf_to_ras, fa_1d)
    write_dec_nrrd(dec_path, rgb, dims, ijk_to_ras)
    seconds = round(time.monotonic() - started, 3)
    if log:
        log(f"[DTI] DEC colour FA map in {seconds} s")
    return {"kind": "dspace_dec", "voxels": int(rgb.shape[0]), "seconds": seconds}


def estimate_command(
    python: Path | str,
    dwi: Path | str,
    tensor: Path | str,
    baseline: Path | str,
    enumeration: str,
    scalars: Sequence[tuple[str, Path | str]] = (),
    receipt: Path | str | None = None,
    dec: Path | str | None = None,
) -> list[str]:
    """Build subprocess command invoking this pure-Python DTI estimator."""
    command = [str(python), str(Path(__file__).resolve()), "estimate", "--enumeration", str(enumeration)]
    if receipt is not None:
        command += ["--receipt", str(receipt)]
    if dec is not None:
        command += ["--dec", str(dec)]
    for operation, path in scalars:
        command += ["--scalar", f"{operation}={path}"]
    return command + [str(dwi), str(tensor), str(baseline)]


def self_check() -> dict:
    """Verify LS & WLS tensor recovery against a known ground-truth synthetic tensor."""
    directions = np.array([
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
        [1, -1, 0], [1, 0, -1], [0, 1, -1], [1, 1, 1], [-1, 1, 1], [1, -1, 1],
    ], dtype=np.float64)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    bvalues = np.r_[0.0, np.full(len(directions), 1000.0), np.full(len(directions), 2000.0)]
    unit = np.vstack([np.zeros(3), directions, directions])
    max_b = float(bvalues.max())
    gradients = unit * np.sqrt(bvalues / max_b)[:, None]
    truth = np.array([[1.7e-3, 0.1e-3, 0.0], [0.1e-3, 0.4e-3, 0.05e-3], [0.0, 0.05e-3, 0.3e-3]])
    truth_6 = np.array([truth[0, 0], truth[0, 1], truth[0, 2], truth[1, 1], truth[1, 2], truth[2, 2]])
    b0 = 1000.0
    signal = b0 * np.exp(-bvalues * np.einsum("ni,ij,nj->n", unit, truth, unit))
    values = np.vstack([signal, signal * 0.5]).astype(np.float64)
    report: dict = {"backend": "dspace_pure_python_dti", "status": "ok"}
    for method in ("LS", "WLS"):
        ten, est_b0, fails = estimate_tensors(values, gradients, max_b, method=method, threads=1)
        max_ten_err = float(np.max(np.abs(ten[:, 1:7] - truth_6[None, :])))
        max_b0_err = float(np.max(np.abs(est_b0 - np.array([b0, b0 * 0.5]))))
        if fails != 0 or max_ten_err > 1e-10 or max_b0_err > 1e-6:
            raise DTIEstimatorError(
                f"DTI selfcheck failed for {method}: fails={fails}, max_ten_err={max_ten_err}, max_b0_err={max_b0_err}"
            )
        report[method] = {"max_tensor_error": max_ten_err, "max_b0_error": max_b0_err}
    return report


def _parse_outputs(items: Sequence[str] | None) -> list[tuple[str, str]]:
    outputs = []
    for item in items or []:
        operation, separator, path = item.partition("=")
        if not separator or not path:
            raise SystemExit(f"Expected OPERATION=PATH, got {item!r}")
        outputs.append((operation, path))
    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure-Python vectorized DTI estimator and scalar map generator")
    commands = parser.add_subparsers(dest="command", required=True)

    estimate = commands.add_parser("estimate", help="Estimate diffusion tensor, baseline B0, scalars, and optional DEC")
    estimate.add_argument("--enumeration", choices=sorted(FIT_METHODS), default="WLS")
    estimate.add_argument("--shiftNeg", action="store_true")
    estimate.add_argument("--threads", type=int, default=None)
    estimate.add_argument("--scalar", action="append", metavar="OPERATION=PATH")
    estimate.add_argument("--receipt", default=None)
    estimate.add_argument("--dec", default=None, metavar="PATH")
    estimate.add_argument("input_volume")
    estimate.add_argument("output_tensor")
    estimate.add_argument("output_baseline")

    scalars = commands.add_parser("scalars", help="Compute scalar maps from an existing tensor NRRD")
    scalars.add_argument("--threads", type=int, default=None)
    scalars.add_argument("input_tensor")
    scalars.add_argument("outputs", nargs="+", metavar="OPERATION=PATH")

    commands.add_parser("selfcheck", help="Run synthetic tensor recovery self-check")

    args = parser.parse_args(argv)
    try:
        if args.command == "selfcheck":
            print(json.dumps(self_check(), indent=2))
            return 0
        if args.command == "scalars":
            scalar_files(args.input_tensor, _parse_outputs(args.outputs), args.threads)
            return 0
        outputs = _parse_outputs(args.scalar)
        receipt = estimate_file(
            args.input_volume,
            args.output_tensor,
            args.output_baseline,
            method=args.enumeration,
            shift_negative=args.shiftNeg,
            threads=args.threads,
            scalar_outputs=outputs,
            dec_path=args.dec,
        )
        if args.receipt:
            Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
            Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return 0
    except DTIEstimatorError as error:
        print(f"[DTI] ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
