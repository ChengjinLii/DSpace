"""Cache-key pins for the gradient-frame fix."""

from __future__ import annotations

from pathlib import Path

BASE_HASH_PINS: dict[str, str] = {}


def gradient_frame_fix_is_no_op(dwi_path) -> bool:
    """True when the 3x3 DWI affine is axis-aligned with a negative determinant."""
    try:
        import nibabel
        import numpy

        matrix = numpy.asarray(nibabel.load(str(Path(dwi_path))).header.get_best_affine(), dtype=float)[:3, :3]
        if not numpy.all(numpy.isfinite(matrix)):
            return False
        nonzero = matrix != 0.0
        if not (numpy.all(nonzero.sum(axis=0) == 1) and numpy.all(nonzero.sum(axis=1) == 1)):
            return False
        return bool(numpy.linalg.det(matrix) < 0.0)
    except Exception:
        return False


def key_sha256(digest: str, no_op: bool) -> str:
    return BASE_HASH_PINS.get(digest, digest) if no_op else digest
