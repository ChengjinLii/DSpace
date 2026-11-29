"""Pure-Python SimpleITK rigid+affine registration and volume resampling.

Standalone ITK-based rigid+affine registration and volume resampling with zero
3D Slicer dependency.

Key conventions preserved:
* ``register_b0_to_atlas(fixed, moving, transform_path)`` performs two-stage
  multi-resolution Mattes Mutual Information registration (Rigid Euler3D ->
  Affine 3D) and writes a standard ITK ``AffineTransform_double_3_3`` ``.tfm``
  representing the exact pull map ``fixed (atlas) LPS -> moving (native) LPS``
  expected by ``DDSurfer``, ``DDParcel``, and ``SimpleITK.Resample``.
* ``resample_volume_with_transform(...)`` transparently handles FreeSurfer
  ``.mgz`` volumes via ``nibabel`` (converting RAS affine to LPS ``sitk.Image``)
  in addition to ``.nii``, ``.nii.gz``, ``.nrrd``, and ``.nhdr``.
* Respects ``DSPACE_STAGE_CPUS`` / ``SLICERDSPACE_STAGE_CPUS`` /
  ``ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`` and stages non-ASCII Windows paths
  safely through an ASCII temporary directory.

CLI usage::

    python -m shared.itk_registration register --fixed atlas.nii.gz --moving b0.nrrd --transform out.tfm
    python -m shared.itk_registration resample --input src.nii.gz --reference atlas.nii.gz \\
        --transform out.tfm --output dst.nii.gz --interpolation linear
    python -m shared.itk_registration invert --transform out.tfm --output out_inv.h5
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys
import time
from typing import Callable, Optional, Sequence

import numpy as np

from shared.external_process import (
    copy_file_atomic,
    link_or_copy_file,
    needs_windows_ascii_staging,
    windows_ascii_temp_dir,
)


def _resolve_threads(threads: int | None = None) -> int:
    if threads is not None and int(threads) > 0:
        return int(threads)
    for key in ("DSPACE_STAGE_CPUS", "SLICERDSPACE_STAGE_CPUS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
        val = os.environ.get(key, "").strip()
        if val.isdigit() and int(val) > 0:
            return int(val)
    return max(1, min(8, os.cpu_count() or 1))


def _image_suffix(path: Path) -> str:
    lower = path.name.lower()
    for compound in (".nii.gz", ".mif.gz", ".raw.gz", ".tar.gz"):
        if lower.endswith(compound):
            return path.name[-len(compound):]
    return path.suffix or ".nii.gz"


def _read_sitk_image(path: Path, *, sitk=None):
    """Read NIfTI/NRRD/NHDR or FreeSurfer ``.mgz`` into a ``SimpleITK.Image`` in LPS space."""
    if sitk is None:
        import SimpleITK as sitk

    path = Path(path)
    lower = path.name.lower()
    if lower.endswith((".mgz", ".mgh")):
        import nibabel as nib

        nii = nib.load(str(path))
        data = np.asarray(nii.dataobj)
        # Convert RAS affine -> LPS spacing, origin, direction
        ras_affine = np.asarray(nii.affine, dtype=np.float64)
        lps_affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ ras_affine
        rot_scale = lps_affine[:3, :3]
        spacing = np.linalg.norm(rot_scale, axis=0)
        spacing = np.where(spacing > 0.0, spacing, 1.0)
        direction = rot_scale / spacing[None, :]
        origin = lps_affine[:3, 3]
        data = np.asarray(data, dtype=data.dtype.newbyteorder("="))
        if data.ndim == 3:
            # SimpleITK expects (z, y, x) array order
            img = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(data, (2, 1, 0))))
        elif data.ndim == 4:
            img = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(data, (2, 1, 0, 3))), isVector=True)
        else:
            raise ValueError(f"Unsupported .mgz dimensionality {data.ndim} for {path}")
        img.SetSpacing(tuple(float(v) for v in spacing))
        img.SetOrigin(tuple(float(v) for v in origin))
        img.SetDirection(tuple(float(v) for v in direction.reshape(-1)))
        return img

    if needs_windows_ascii_staging(path):
        with windows_ascii_temp_dir(prefix="sitk_rd_") as stage_dir:
            staged = _stage_image_for_itk(path, stage_dir, "in")
            return sitk.ReadImage(str(staged))
    return sitk.ReadImage(str(path))


def _stage_image_for_itk(path: Path, stage_dir: Path, stem: str) -> Path:
    src = Path(path)
    if src.suffix.lower() == ".nhdr":
        lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
        updated = []
        for line in lines:
            if line.lstrip().lower().startswith(("data file:", "datafile:")):
                _, _, target_str = line.partition(":")
                target = Path(target_str.strip())
                if not target.is_absolute():
                    target = (src.parent / target).resolve()
                staged_data = link_or_copy_file(target, stage_dir / f"{stem}_data{_image_suffix(target)}")
                updated.append(f"data file: {staged_data.name}")
            else:
                updated.append(line)
        staged_nhdr = stage_dir / f"{stem}.nhdr"
        staged_nhdr.write_text("\n".join(updated) + "\n", encoding="utf-8")
        return staged_nhdr
    return link_or_copy_file(src, stage_dir / f"{stem}{_image_suffix(src)}")


def _write_sitk_image(img, output_path: Path, *, sitk=None) -> None:
    if sitk is None:
        import SimpleITK as sitk

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if needs_windows_ascii_staging(out):
        with windows_ascii_temp_dir(prefix="sitk_wr_") as stage_dir:
            staged = stage_dir / f"out{_image_suffix(out)}"
            sitk.WriteImage(img, str(staged))
            copy_file_atomic(staged, out)
        return
    sitk.WriteImage(img, str(out))


def _write_sitk_transform(transform, output_path: Path, *, sitk=None) -> None:
    if sitk is None:
        import SimpleITK as sitk

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if needs_windows_ascii_staging(out):
        with windows_ascii_temp_dir(prefix="sitk_tx_") as stage_dir:
            staged = stage_dir / f"tx{_image_suffix(out)}"
            sitk.WriteTransform(transform, str(staged))
            copy_file_atomic(staged, out)
        return
    sitk.WriteTransform(transform, str(out))


def _read_sitk_transform(path: Path, *, sitk=None):
    if sitk is None:
        import SimpleITK as sitk

    src = Path(path)
    if needs_windows_ascii_staging(src):
        with windows_ascii_temp_dir(prefix="sitk_txr_") as stage_dir:
            staged = link_or_copy_file(src, stage_dir / f"tx{_image_suffix(src)}")
            return sitk.ReadTransform(str(staged))
    return sitk.ReadTransform(str(src))


def _pyramid_schedule(fixed_size: Sequence[int]) -> tuple[list[int], list[float]]:
    min_dim = min(int(d) for d in fixed_size[:3])
    if min_dim >= 48:
        return [4, 2, 1], [2.0, 1.0, 0.0]
    if min_dim >= 20:
        return [2, 1], [1.0, 0.0]
    return [1], [0.0]


def register_b0_to_atlas(
    fixed_path: Path | str,
    moving_path: Path | str,
    output_transform_path: Path | str,
    *,
    threads: int | None = None,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    """Two-stage Rigid (Euler3D) -> Affine 3D Mattes MI registration writing an ITK ``.tfm``.

    Follows the ITK pull-map convention:
    ``fixed = atlas``, ``moving = native b0``, saving the pull map
    ``fixed (atlas) LPS -> moving (native) LPS`` as a single ``AffineTransform_double_3_3``.
    """
    import SimpleITK as sitk

    started = time.monotonic()
    nthreads = _resolve_threads(threads)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(nthreads)

    fixed = sitk.Cast(_read_sitk_image(Path(fixed_path), sitk=sitk), sitk.sitkFloat32)
    moving = sitk.Cast(_read_sitk_image(Path(moving_path), sitk=sitk), sitk.sitkFloat32)
    shrink_factors, smoothing_sigmas = _pyramid_schedule(fixed.GetSize())
    total_voxels = max(1, int(fixed.GetNumberOfPixels()))
    adaptive_sampling = min(1.0, max(0.10, 40_000.0 / float(total_voxels)))

    def _configure_registration(initial_tx, *, learning_rate: float, iterations: int, sampling: float):
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
        if sampling >= 0.99:
            reg.SetMetricSamplingStrategy(reg.NONE)
        else:
            reg.SetMetricSamplingStrategy(reg.RANDOM)
            reg.SetMetricSamplingPercentage(sampling, seed=42)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsGradientDescentLineSearch(
            learningRate=learning_rate,
            numberOfIterations=iterations,
            convergenceMinimumValue=1e-6,
            convergenceWindowSize=10,
            estimateLearningRate=reg.Once,
        )
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetShrinkFactorsPerLevel(shrinkFactors=shrink_factors)
        reg.SetSmoothingSigmasPerLevel(smoothingSigmas=smoothing_sigmas)
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        reg.SetInitialTransform(initial_tx, inPlace=True)
        return reg

    # Stage 1: Rigid initialization via intensity moments (fallback to geometry center) + Euler3D optimization
    try:
        rigid_init = sitk.CenteredTransformInitializer(
            fixed,
            moving,
            sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.MOMENTS,
        )
    except Exception:
        rigid_init = sitk.CenteredTransformInitializer(
            fixed,
            moving,
            sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )
    reg_rigid = _configure_registration(rigid_init, learning_rate=1.0, iterations=150, sampling=adaptive_sampling)
    rigid_final = reg_rigid.Execute(fixed, moving)

    # Convert Stage-1 rigid transform into a single AffineTransform(3)
    affine_tx = sitk.AffineTransform(3)
    affine_tx.SetCenter(rigid_final.GetFixedParameters()[:3])
    affine_tx.SetMatrix(rigid_final.GetMatrix())
    affine_tx.SetTranslation(rigid_final.GetTranslation())

    # Stage 2: Affine refinement
    reg_affine = _configure_registration(affine_tx, learning_rate=1.0, iterations=150, sampling=adaptive_sampling)
    affine_final = reg_affine.Execute(fixed, moving)

    # Ensure we serialize a single clean AffineTransform (not a CompositeTransform)
    if isinstance(affine_final, sitk.CompositeTransform) and affine_final.GetNumberOfTransforms() == 1:
        affine_final = affine_final.GetNthTransform(0)

    out_path = Path(output_transform_path)
    _write_sitk_transform(affine_final, out_path, sitk=sitk)
    elapsed = time.monotonic() - started
    if log:
        log(
            f"[ITKReg] Rigid+Affine registration finished in {elapsed:.2f} s "
            f"(metric={reg_affine.GetMetricValue():.4f}, threads={nthreads}) -> {out_path}"
        )
    return out_path


def write_inverse_transform(forward_path: Path | str, inverse_path: Path | str) -> Path:
    """Invert an ITK linear transform and save it (``.h5`` or ``.tfm``)."""
    import SimpleITK as sitk

    tx = _read_sitk_transform(Path(forward_path), sitk=sitk)
    inv = tx.GetInverse()
    out = Path(inverse_path)
    _write_sitk_transform(inv, out, sitk=sitk)
    return out


def resample_volume_with_transform(
    input_path: Path | str,
    reference_path: Path | str,
    transform_path: Path | str,
    output_path: Path | str,
    *,
    interpolation: str = "linear",
    default_value: float = 0.0,
    threads: int | None = None,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    """Resample ``input_path`` onto ``reference_path`` grid using ITK ``transform_path``."""
    import SimpleITK as sitk

    nthreads = _resolve_threads(threads)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(nthreads)

    interp_key = str(interpolation or "linear").strip().lower()
    interp_map = {
        "linear": sitk.sitkLinear,
        "trilinear": sitk.sitkLinear,
        "nn": sitk.sitkNearestNeighbor,
        "nearest": sitk.sitkNearestNeighbor,
        "nearestneighbor": sitk.sitkNearestNeighbor,
        "bspline": sitk.sitkBSpline,
        "cubic": sitk.sitkBSpline,
        "ws": sitk.sitkHammingWindowedSinc,
        "windowedsinc": sitk.sitkHammingWindowedSinc,
    }
    if interp_key not in interp_map:
        raise ValueError(f"Unsupported interpolation mode: {interpolation!r}")

    src_img = _read_sitk_image(Path(input_path), sitk=sitk)
    ref_img = _read_sitk_image(Path(reference_path), sitk=sitk)
    transform = _read_sitk_transform(Path(transform_path), sitk=sitk)

    # Preserve source pixel type (especially integer labels for nn interpolation)
    out_pixel_id = src_img.GetPixelID()
    resampled = sitk.Resample(
        src_img,
        ref_img,
        transform,
        interp_map[interp_key],
        float(default_value),
        out_pixel_id,
    )
    out_path = Path(output_path)
    _write_sitk_image(resampled, out_path, sitk=sitk)
    if log:
        log(f"[ITKReg] Resampled {Path(input_path).name} ({interp_key}) -> {out_path.name}")
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure-Python SimpleITK registration and resampling CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_reg = sub.add_parser("register", help="Rigid+Affine Mattes MI registration")
    p_reg.add_argument("--fixed", required=True)
    p_reg.add_argument("--moving", required=True)
    p_reg.add_argument("--transform", required=True)
    p_reg.add_argument("--threads", type=int, default=None)

    p_res = sub.add_parser("resample", help="Resample image with ITK transform")
    p_res.add_argument("--input", required=True)
    p_res.add_argument("--reference", required=True)
    p_res.add_argument("--transform", required=True)
    p_res.add_argument("--output", required=True)
    p_res.add_argument("--interpolation", default="linear")
    p_res.add_argument("--default-value", type=float, default=0.0)
    p_res.add_argument("--threads", type=int, default=None)

    p_inv = sub.add_parser("invert", help="Write inverse ITK transform")
    p_inv.add_argument("--transform", required=True)
    p_inv.add_argument("--output", required=True)

    args = parser.parse_args(argv)
    if args.command == "register":
        register_b0_to_atlas(args.fixed, args.moving, args.transform, threads=args.threads, log=print)
    elif args.command == "resample":
        resample_volume_with_transform(
            args.input,
            args.reference,
            args.transform,
            args.output,
            interpolation=args.interpolation,
            default_value=args.default_value,
            threads=args.threads,
            log=print,
        )
    elif args.command == "invert":
        write_inverse_transform(args.transform, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
