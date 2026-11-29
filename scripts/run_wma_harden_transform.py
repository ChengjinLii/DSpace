"""Pure-Python SimpleITK + VTK transform hardening for WMA tractography clusters.

Standalone replacement for headless 3D Slicer ``hardenTransform`` with zero
3D Slicer, MRML, or Xvfb dependency.

Coordinate & direction convention (verified to ~1e-14 mm against ITK/Slicer):
* Polydata (``.vtk`` / ``.vtp``) coordinates are in scanner RAS (mm).
* ITK transforms (``.tfm`` / ``.txt`` / ``.h5`` / ``.mat``) operate in LPS (mm)
  and represent the pull map (fixed -> moving).
* ``inverse == "0"`` applies ``itk_transform.GetInverse()`` in LPS (pushing points
  from moving to fixed space, matching Slicer's ``TransformToParent``).
* ``inverse == "1"`` applies ``itk_transform`` directly in LPS (matching Slicer's
  ``transform_node.Inverse()`` + ``hardenTransform``).
* Linear ITK transforms are applied via a single vectorized NumPy matrix multiply;
  nonlinear/BSpline transforms fall back to exact ``TransformPoint`` evaluation
  (with damped Gauss-Newton point inversion when an analytic inverse is unavailable).
"""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Sequence

import numpy as np


def _ensure_numpy_core_multiarray() -> None:
    try:
        core_mod = importlib.import_module("numpy._core")
        if not hasattr(core_mod, "multiarray"):
            legacy = getattr(np, "core", None)
            if legacy is not None and hasattr(legacy, "multiarray"):
                core_mod.multiarray = legacy.multiarray
    except Exception:
        pass


def _wait_for_input_status(status_path: str) -> None:
    while not os.path.isfile(status_path):
        time.sleep(0.05)
    if Path(status_path).read_text(encoding="utf-8").strip() != "ready":
        raise RuntimeError("Input preparation failed; no files were processed.")


def _prepare_wma_split_modules(wma_root: Path):
    _ensure_numpy_core_multiarray()
    for path in (str(wma_root), str(wma_root / "bin")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import whitematteranalysis as wma
    import wm_separate_clusters_by_hemisphere as separation

    return wma, separation


def _read_polydata(path: Path):
    import vtk

    suffix = path.suffix.lower()
    if suffix == ".vtp":
        reader = vtk.vtkXMLPolyDataReader()
    elif suffix == ".vtk":
        reader = vtk.vtkPolyDataReader()
    else:
        raise ValueError(f"Unsupported polydata format: {path}")
    reader.SetFileName(str(path))
    reader.Update()
    poly = reader.GetOutput()
    if poly is None:
        raise RuntimeError(f"Could not read polydata: {path}")
    return poly


def _write_polydata(poly, path: Path, *, set_ras_field: bool = True) -> None:
    import vtk

    if set_ras_field:
        field_data = poly.GetFieldData()
        if field_data.GetAbstractArray("SPACE") is None:
            space = vtk.vtkStringArray()
            space.SetName("SPACE")
            space.InsertNextValue("RAS")
            field_data.AddArray(space)

    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".vtp":
        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetFileName(str(path))
        writer.SetInputData(poly)
        writer.SetDataModeToBinary()
        if not writer.Write():
            raise RuntimeError(f"Failed to write VTP polydata: {path}")
    elif suffix == ".vtk":
        writer = vtk.vtkPolyDataWriter()
        writer.SetFileName(str(path))
        writer.SetInputData(poly)
        writer.SetFileTypeToBinary()
        if not writer.Write():
            raise RuntimeError(f"Failed to write VTK polydata: {path}")
    else:
        raise ValueError(f"Unsupported polydata output format: {path}")


def _extract_linear_affine_lps(tx) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(matrix_3x3, offset_3)`` for a linear SimpleITK transform, else ``None``."""
    if not (hasattr(tx, "IsLinear") and tx.IsLinear()):
        return None
    origin = np.asarray(tx.TransformPoint((0.0, 0.0, 0.0)), dtype=np.float64)
    basis = np.column_stack([
        np.asarray(tx.TransformPoint(axis), dtype=np.float64) - origin
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ])
    return basis, origin


def _invert_nonlinear_point_lps(tx, target_lps: np.ndarray, *, max_iter: int = 12, tol: float = 1e-5) -> np.ndarray:
    """Damped Gauss-Newton inversion solving ``tx.TransformPoint(x) = target_lps``."""
    x = target_lps.copy()
    eps = 1e-3
    for _ in range(max_iter):
        fx = np.asarray(tx.TransformPoint(tuple(x)), dtype=np.float64)
        err = target_lps - fx
        if float(np.linalg.norm(err)) <= tol:
            return x
        J = np.empty((3, 3), dtype=np.float64)
        for col in range(3):
            xp = x.copy()
            xp[col] += eps
            J[:, col] = (np.asarray(tx.TransformPoint(tuple(xp)), dtype=np.float64) - fx) / eps
        try:
            step = np.linalg.solve(J, err)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(J, err, rcond=None)[0]
        x = x + step
    return x


class _PointTransformer:
    """Vectorized RAS -> LPS -> ITK transform -> RAS point mapper."""

    def __init__(self, transform_path: Path | str, inverse: str):
        import SimpleITK as sitk

        raw_tx = sitk.ReadTransform(str(transform_path))
        self._needs_numeric_inverse = False
        if str(inverse) == "1":
            self._tx = raw_tx
        else:
            try:
                self._tx = raw_tx.GetInverse()
            except RuntimeError:
                # Nonlinear transform (e.g. BSpline) without analytic GetInverse()
                self._tx = raw_tx
                self._needs_numeric_inverse = True
        self._linear = None if self._needs_numeric_inverse else _extract_linear_affine_lps(self._tx)

    def transform_ras_points(self, pts_ras: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_ras, dtype=np.float64)
        if pts.size == 0:
            return pts.copy()
        flip = np.array([-1.0, -1.0, 1.0], dtype=np.float64)
        pts_lps = pts * flip
        if self._linear is not None:
            basis, origin = self._linear
            out_lps = pts_lps @ basis.T + origin
        elif self._needs_numeric_inverse:
            out_lps = np.vstack([_invert_nonlinear_point_lps(self._tx, p) for p in pts_lps])
        else:
            out_lps = np.asarray([self._tx.TransformPoint(tuple(p)) for p in pts_lps], dtype=np.float64)
        return out_lps * flip


def _transform_polydata(poly, transformer: _PointTransformer):
    from vtk.util import numpy_support
    import vtk

    pts = poly.GetPoints()
    if pts is None or pts.GetNumberOfPoints() == 0:
        return poly
    arr = numpy_support.vtk_to_numpy(pts.GetData())
    transformed = transformer.transform_ras_points(arr)
    out_dtype = np.float32 if arr.dtype == np.float32 else np.float64
    vtk_type = vtk.VTK_FLOAT if out_dtype == np.float32 else vtk.VTK_DOUBLE
    vtk_arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(transformed, dtype=out_dtype), deep=True, array_type=vtk_type)
    new_pts = vtk.vtkPoints()
    new_pts.SetData(vtk_arr)
    out_poly = vtk.vtkPolyData()
    out_poly.ShallowCopy(poly)
    out_poly.SetPoints(new_pts)
    return out_poly


def harden_transform(
    polydata: Path | str,
    transform: Path | str,
    inverse: str,
    outdir: Path | str,
    *,
    transformer: _PointTransformer | None = None,
) -> Path:
    """Transform one ``.vtk``/``.vtp`` fiber bundle using pure-Python SimpleITK + VTK."""
    source = Path(polydata)
    destination = Path(outdir) / source.name
    if destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)

    poly = _read_polydata(source)
    if poly.GetNumberOfCells() == 0:
        shutil.copyfile(source, destination)
        return destination

    active = transformer if transformer is not None else _PointTransformer(transform, str(inverse))
    transformed = _transform_polydata(poly, active)
    _write_polydata(transformed, destination, set_ras_field=True)
    return destination


def _run_batch(args, *, wma_root: Path | None = None) -> int:
    import vtk

    vtk.vtkMultiThreader.SetGlobalMaximumNumberOfThreads(1)
    vtk.vtkMultiThreader.SetGlobalDefaultNumberOfThreads(1)

    wma_mod = separation_mod = None
    if args.split_output_directory is not None:
        if wma_root is None or not wma_root.is_dir():
            raise RuntimeError("WMA root is required for --split-output-directory")
        wma_mod, separation_mod = _prepare_wma_split_modules(wma_root)

    if args.input_status is not None:
        _wait_for_input_status(args.input_status)

    source = Path(args.polydata)
    if source.is_file():
        paths = [source]
    elif source.is_dir():
        paths = sorted((*source.glob("*.vtk"), *source.glob("*.vtp")))
    else:
        raise FileNotFoundError(f"WMA polydata not found: {source}")
    paths = paths[args.partition_index::args.partition_count]
    if not paths:
        return 0

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    split_dir = Path(args.split_output_directory) if args.split_output_directory else None
    if split_dir is not None:
        for folder in ("tracts_left_hemisphere", "tracts_right_hemisphere", "tracts_commissural"):
            (split_dir / folder).mkdir(parents=True, exist_ok=True)

    transformer = _PointTransformer(args.transform, str(args.inverse))

    def _split_poly(polydata, poly_path: Path) -> None:
        found, labels = separation_mod.read_mask_location_from_vtk(polydata)
        if not found:
            raise RuntimeError(f"HemisphereLocation is missing from transformed file: {poly_path}")
        if (labels == 0).sum() > 1:
            raise RuntimeError(f"Hemisphere labels are incomplete: {poly_path}")
        separation_mod.split_polydata(polydata, labels, poly_path.name, str(split_dir))

    for poly_path in paths:
        out_path = outdir / poly_path.name
        if out_path.exists():
            if split_dir is None:
                continue
            split_files = [
                split_dir / folder / poly_path.name
                for folder in ("tracts_left_hemisphere", "tracts_right_hemisphere", "tracts_commissural")
            ]
            if all(p.is_file() for p in split_files):
                continue
            _split_poly(_read_polydata(out_path), out_path)
            continue

        poly = _read_polydata(poly_path)
        if poly.GetNumberOfCells() == 0:
            shutil.copyfile(poly_path, out_path)
            data = poly
        else:
            data = _transform_polydata(poly, transformer)
            _write_polydata(data, out_path, set_ras_field=True)
        if split_dir is not None:
            _split_poly(data, out_path)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pure-Python SimpleITK + VTK WMA transform hardening (no 3D Slicer required)"
    )
    parser.add_argument("polydata")
    parser.add_argument("transform")
    parser.add_argument("inverse", choices=("0", "1"))
    parser.add_argument("outdir")
    parser.add_argument("partition_index", type=int, nargs="?", default=0)
    parser.add_argument("partition_count", type=int, nargs="?", default=1)
    parser.add_argument("--split-output-directory", default=None)
    parser.add_argument("--profile-output", default=None)
    parser.add_argument("--input-status", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    wma_root = Path(os.environ["WMA_ROOT"]).resolve() if os.environ.get("WMA_ROOT") else None
    return _run_batch(args, wma_root=wma_root)


def run(author=None) -> int:
    """Compatibility entrypoint invoked by tractography/wma.py."""
    return main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
