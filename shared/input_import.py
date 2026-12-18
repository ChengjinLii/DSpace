"""Prepare external DWI inputs into the SlicerDSpace subject-root layout."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from shared.external_process import (
    copy_file_atomic,
    needs_windows_ascii_staging,
    subprocess_no_window_kwargs,
    text_subprocess_kwargs,
    windows_ascii_temp_dir,
)


ImportSourceKind = Literal["canonical", "dicom", "nifti", "nrrd"]
ImportBackend = Literal["auto", "copy", "dcm2niix", "mrconvert", "python_nrrd"]
ImportOutputKind = Literal["canonical-nifti", "compat-nrrd"]


CANONICAL_INPUT_FILES = ("data.nii.gz", "bvals", "bvecs")
NIFTI_SUFFIXES = (".nii", ".nii.gz")
NRRD_SUFFIXES = (".nrrd", ".nhdr")


@dataclass(frozen=True)
class InputImportConfig:
    """Options for preparing an external DWI source into a subject root."""

    source: Path
    subject_root: Path
    subject_id: str
    source_kind: ImportSourceKind = "canonical"
    backend: ImportBackend = "auto"
    output_kind: ImportOutputKind = "canonical-nifti"
    bval_path: Path | None = None
    bvec_path: Path | None = None
    metadata_path: Path | None = None
    mask_path: Path | None = None
    dcm2niix_executable: Path | None = None
    mrconvert_executable: Path | None = None
    dry_run: bool = False
    force: bool = False
    # D3: the identity of the user's real source, given by a wrapper that imports a temporary copy of it
    # (detached NRRD header, chosen DICOM series). None: prepare_inputs computes it from ``source``.
    source_signatures: dict[str, Any] | None = None
    dicom_series: dict[str, Any] | None = None


def detect_import_source_kind(path: Path) -> ImportSourceKind:
    """Detect the most likely import source kind."""

    resolved = path.expanduser()
    if resolved.is_dir():
        input_dir = resolved / "input"
        if input_dir.is_dir() and all((input_dir / name).is_file() for name in CANONICAL_INPUT_FILES):
            return "canonical"
        if all((resolved / name).is_file() for name in CANONICAL_INPUT_FILES):
            return "canonical"
        return "dicom"
    name = resolved.name.lower()
    if name.endswith(NRRD_SUFFIXES):
        return "nrrd"
    if name.endswith(NIFTI_SUFFIXES):
        return "nifti"
    raise ValueError(f"Unsupported import source: {path}")


def packaged_dcm2niix() -> Path | None:
    """Executable of the pip package ``dcm2niix`` installed in this Python, found through its module (B6).

    S-N4: only string or path attributes count; anything else falls back. The wheel puts the executable at
    ``<site>/bin/dcm2niix`` beside the module folder, so that place is searched too.
    """
    try:
        import dcm2niix
    except ImportError:
        return None
    candidates = []
    for value in (getattr(dcm2niix, "bin_path", None), getattr(dcm2niix, "bin", None)):
        if isinstance(value, (str, os.PathLike)) and str(value):
            candidates.append(Path(value))
    module_file = getattr(dcm2niix, "__file__", None)
    if isinstance(module_file, (str, os.PathLike)) and str(module_file):
        folder = Path(module_file).parent
        candidates.extend([
            folder.parent / "bin" / "dcm2niix",
            folder.parent / "Scripts" / "dcm2niix",
            folder.parent.parent / "bin" / "dcm2niix",
            folder.parent.parent / "Scripts" / "dcm2niix",
            folder / "bin" / "dcm2niix",
        ])
    for path in candidates:
        for candidate in (path, path.with_name(path.name + ".exe")):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
    return None


def find_dcm2niix() -> str | None:
    """dcm2niix lookup order: the installed package first, then PATH (B6)."""
    package = packaged_dcm2niix()
    return package.as_posix() if package else shutil.which("dcm2niix")


def _resolve_executable(explicit: Path | None, name: str) -> str:
    if explicit:
        return explicit.expanduser().as_posix()
    found = find_dcm2niix() if name == "dcm2niix" else shutil.which(name)
    if found:
        return found
    return name


def _sidecar_for(source: Path, suffix: str) -> Path:
    name = source.name
    if name.endswith(".nii.gz"):
        return source.with_name(name[:-7] + suffix)
    return source.with_suffix(suffix)


def _copy_file(source: Path, target: Path, *, force: bool) -> None:
    if target.exists():
        try:
            if source.expanduser().resolve() == target.expanduser().resolve():
                return
        except OSError:
            pass
        if not force:
            raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _try_cow_clone(source: Path, target: Path) -> bool:
    """Try filesystem copy-on-write clone (APFS clonefile / Linux FICLONE) without sharing mutable inodes."""
    if sys.platform == "darwin":
        try:
            import ctypes

            libc = ctypes.CDLL(None, use_errno=True)
            clonefile = libc.clonefile
            clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
            clonefile.restype = ctypes.c_int
            target.unlink(missing_ok=True)
            if clonefile(os.fsencode(source), os.fsencode(target), 0) == 0:
                return True
        except Exception:
            pass
        target.unlink(missing_ok=True)
        return False
    if sys.platform.startswith("linux"):
        try:
            import fcntl

            ficlone = 0x40049409  # Linux UAPI FICLONE = _IOW(0x94, 9, int)
            with source.open("rb") as src_fh, target.open("wb") as dst_fh:
                fcntl.ioctl(dst_fh.fileno(), ficlone, src_fh.fileno())
            return True
        except Exception:
            target.unlink(missing_ok=True)
            return False
    return False


def _clone_or_copy_file(source: Path, target: Path, *, force: bool) -> str:
    """Stage ``source`` at ``target`` via CoW reflink when available, falling back to isolated copy."""
    if target.exists():
        try:
            if source.expanduser().resolve() == target.expanduser().resolve():
                return "same_path"
        except OSError:
            pass
        if not force:
            raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".stage-", suffix=target.suffix or ".tmp", dir=target.parent)
    os.close(fd)
    temporary = Path(tmp_name)
    try:
        if _try_cow_clone(source, temporary):
            os.replace(temporary, target)
            return "reflink"
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
        return "copy"
    finally:
        temporary.unlink(missing_ok=True)


def _write_text_file(content: str, target: Path, *, force: bool) -> None:
    if target.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _run(command: list[str], *, dry_run: bool, cwd: Path | None = None) -> dict[str, Any]:
    if dry_run:
        return {"command": command, "returncode": None, "stdout": "", "stderr": "", "dry_run": True}
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **subprocess_no_window_kwargs(**text_subprocess_kwargs()),
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Input import backend executable was not found: {command[0]}. "
            "Install dcm2niix / MRtrix3 or pass an explicit converter path."
        ) from exc
    result = {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "dry_run": False,
    }
    if completed.returncode != 0:
        details = (completed.stderr or completed.stdout).strip()
        detail_suffix = f"\n{details[-4000:]}" if details else ""
        raise RuntimeError(
            f"Input import command failed with exit code {completed.returncode}: {' '.join(command)}{detail_suffix}"
        )
    return result


def _convert_nrrd_to_fsl_python(source: Path, targets: dict[str, Path], *, dry_run: bool = False) -> dict[str, Any]:
    """Pure-Python lossless NRRD/NHDR -> canonical NIfTI + FSL bvals/bvecs conversion."""
    if dry_run:
        return {"backend": "python_nrrd", "source": source.as_posix(), "dry_run": True}

    import nibabel as nib
    import nrrd
    import numpy as np
    from shared import gradient_frame

    data, header = nrrd.read(str(source))
    if data.ndim != 4:
        raise ValueError(f"Expected 4D diffusion NRRD/NHDR, got {data.ndim}D ({data.shape}): {source}")

    kinds = [str(k).lower() for k in header.get("kinds", [])]
    dirs = header.get("space directions")
    if dirs is None:
        raise ValueError(f"NRRD header is missing 'space directions': {source}")
    spatial_axes: list[int] = []
    grad_axes: list[int] = []
    cols: list[np.ndarray] = []
    for axis, entry in enumerate(dirs):
        arr = np.asarray(entry, dtype=float)
        if arr.ndim == 1 and arr.size == 3 and np.all(np.isfinite(arr)):
            spatial_axes.append(axis)
            cols.append(arr)
        else:
            grad_axes.append(axis)
    if len(spatial_axes) != 3 or len(grad_axes) != 1:
        raise ValueError(f"Expected 3 spatial axes and 1 diffusion axis in NRRD header (kinds={kinds}): {source}")

    grad_axis = grad_axes[0]
    vol4d = np.moveaxis(data, grad_axis, -1)
    n_vols = int(vol4d.shape[3])

    space_str = str(header.get("space", "right-anterior-superior")).strip()
    signs = gradient_frame.space_to_ras_signs(space_str)
    origin = np.asarray(header.get("space origin", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
    affine_space = np.eye(4, dtype=float)
    affine_space[:3, :3] = np.column_stack(cols)
    affine_space[:3, 3] = origin
    ras_affine = np.diag([*signs, 1.0]) @ affine_space

    ref_b = float(header.get("DWMRI_b-value", 0.0))
    keys = [f"DWMRI_gradient_{idx:04d}" for idx in range(n_vols)]
    if any(k not in header for k in keys):
        raise ValueError(f"Source NRRD gradient keys are not numbered 0000 to {n_vols - 1}: {source}")
    raw_vecs = np.array([gradient_frame.parse_nrrd_vector(header[k]) for k in keys], dtype=float)
    norms = np.linalg.norm(raw_vecs, axis=1)
    bvals = ref_b * (norms ** 2)

    frame = np.asarray(header.get("measurement frame", np.eye(3)), dtype=float).T
    world = gradient_frame.nrrd_to_world(raw_vecs, space_str, frame)
    moving = np.linalg.norm(world, axis=1) > gradient_frame.ZERO_GRADIENT_NORM
    fsl_bvecs = np.zeros((n_vols, 3), dtype=float)
    if moving.any():
        unit_world = world[moving] / np.linalg.norm(world[moving], axis=1, keepdims=True)
        expected = gradient_frame.world_to_fsl(unit_world, ras_affine)
        fsl_bvecs[moving] = expected / np.linalg.norm(expected, axis=1, keepdims=True)

    targets["dwi"].parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(vol4d, ras_affine), str(targets["dwi"]))
    targets["bvals"].write_text(" ".join(f"{float(b):g}" for b in bvals) + "\n", encoding="utf-8")
    bvec_lines = "\n".join(
        " ".join("0" if val == 0 else repr(float(val)) for val in fsl_bvecs[:, axis])
        for axis in range(3)
    ) + "\n"
    targets["bvecs"].write_text(bvec_lines, encoding="utf-8")
    return {
        "backend": "python_nrrd",
        "source": source.as_posix(),
        "returncode": 0,
        "dry_run": False,
        "volumes": n_vols,
    }


def _nrrd_import_gradient_check(source: Path, targets: dict[str, Path]) -> dict[str, Any]:
    """Compare imported bvecs against source NRRD gradients using the exact FSL rule."""
    import nibabel as nib
    import nrrd
    import numpy as np

    from shared import gradient_frame

    header = nrrd.read_header(str(source))
    count = sum(1 for key in header if str(key).startswith("DWMRI_gradient_"))
    keys = ["DWMRI_gradient_%04d" % index for index in range(count)]
    if any(key not in header for key in keys):
        raise ValueError(f"Source NRRD gradient keys are not numbered 0000 to N-1: {source}")
    if count == 0:
        return dict(count=0, max_error_deg=0.0, rows=None)
    bvecs = np.loadtxt(targets["bvecs"], ndmin=2)
    if bvecs.shape == (3, count):
        bvecs = bvecs.T
    if bvecs.shape != (count, 3):
        raise ValueError(f"The imported bvec file has {bvecs.shape} entries; the source NRRD has {count} gradients")
    frame = np.asarray(header.get("measurement frame", np.eye(3)), dtype=float).T
    values = np.array([gradient_frame.parse_nrrd_vector(header[key]) for key in keys])
    world = gradient_frame.nrrd_to_world(values, header["space"], frame)
    affine = nib.load(str(targets["dwi"])).affine
    source_moving = np.linalg.norm(world, axis=1) > gradient_frame.ZERO_GRADIENT_NORM
    imported_moving = np.linalg.norm(bvecs, axis=1) > gradient_frame.ZERO_GRADIENT_NORM
    if not np.array_equal(source_moving, imported_moving):
        raise ValueError("The imported bvec file and the source NRRD disagree on which volumes are b = 0")
    rows = bvecs.copy()
    error = 0.0
    if source_moving.any():
        unit = world[source_moving] / np.linalg.norm(world[source_moving], axis=1, keepdims=True)
        expected = gradient_frame.world_to_fsl(unit, affine)
        rows[source_moving] = expected / np.linalg.norm(expected, axis=1, keepdims=True)
        error = float(gradient_frame.axis_angle_degrees(bvecs[source_moving], rows[source_moving]).max())
    return dict(count=count, max_error_deg=error, rows=rows)


def _nrrd_metadata_current(input_dir: Path, expected: dict[str, Any] | None) -> bool:
    """A receipt alone cannot guarantee the published sidecar still exists and matches."""
    if expected is None:
        return True
    actual = _path_signature(input_dir / "dwi.json", hash_contents=True)
    return actual is not None and actual["sha256"] == expected.get("sha256")


def _nrrd_import_gradients_current(source: Path, targets: dict[str, Path]) -> bool:
    from shared import gradient_frame

    try:
        return _nrrd_import_gradient_check(source, targets)["max_error_deg"] <= gradient_frame.KEEP_TOLERANCE_DEG
    except Exception:
        return False


def _normalize_dcm2niix_outputs(input_dir: Path, *, force: bool, dry_run: bool) -> list[dict[str, str]]:
    # dcm2niix can add a suffix when another series (e.g. a localizer) used
    # the requested basename first. Keep the image and all sidecars together.
    stem = "data"
    image_name = "data.nii.gz"
    if not dry_run:
        candidates = []
        for image in sorted(input_dir.glob("*.nii*")):
            if not image.name.endswith((".nii", ".nii.gz")):
                continue
            name = image.name.removesuffix(".gz").removesuffix(".nii")
            bval, bvec = (input_dir / (name + suffix) for suffix in (".bval", ".bvec"))
            if bval.is_file() != bvec.is_file():
                raise ValueError(f"Incomplete DICOM diffusion gradients for {image.name}; select the original DWI series.")
            if bval.is_file():
                candidates.append((image, name))
        if len(candidates) != 1:
            raise ValueError(f"Found {len(candidates)} image(s) with diffusion gradients; "
                             "select exactly one original directional DWI series in the DICOM folder.")
        image, stem = candidates[0]
        image_name = image.name
    expected = {}
    if image_name != "data.nii.gz":
        expected[image_name] = "data.nii.gz"
    expected.update({stem + ".bval": "bvals", stem + ".bvec": "bvecs", stem + ".json": "dwi.json"})
    actions: list[dict[str, str]] = []
    for source_name, target_name in expected.items():
        source = input_dir / source_name
        target = input_dir / target_name
        actions.append({"source": source.as_posix(), "target": target.as_posix()})
        if dry_run:
            continue
        if source.is_file():
            if target.exists() and not force:
                raise FileExistsError(f"Refusing to overwrite existing file: {target}")
            if source.suffix == ".nii":
                with source.open("rb") as raw, gzip.open(target, "wb") as compressed:
                    shutil.copyfileobj(raw, compressed, length=1024 * 1024)
            else:
                source.replace(target)
    return actions


def _canonical_targets(subject_root: Path) -> dict[str, Path]:
    input_dir = subject_root / "input"
    return {
        "input_dir": input_dir,
        "dwi": input_dir / "data.nii.gz",
        "bvals": input_dir / "bvals",
        "bvecs": input_dir / "bvecs",
        "metadata": input_dir / "dwi.json",
        "mask": input_dir / "nodif_brain_mask.nii.gz",
        "manifest": input_dir / "input_import_manifest.json",
        "compat_nrrd": subject_root / "cache" / "imported_nrrd" / "data.nhdr",
    }


def build_import_plan(config: InputImportConfig) -> dict[str, Any]:
    """Build a serializable input-import plan without mutating the filesystem."""

    source = config.source.expanduser().resolve()
    subject_root = config.subject_root.expanduser().resolve()
    source_kind = config.source_kind if config.source_kind != "canonical" else detect_import_source_kind(source)
    backend = _select_backend(
        source_kind,
        config.backend,
        config.output_kind,
        dcm2niix_executable=config.dcm2niix_executable,
    )
    if source_kind == "dicom" and config.output_kind == "compat-nrrd":
        raise ValueError("Standalone DICOM import produces canonical NIfTI; use --output-kind canonical-nifti.")
    targets = _canonical_targets(subject_root)
    command: list[str] | None = None

    if backend == "dcm2niix":
        command = [
            _resolve_executable(config.dcm2niix_executable, "dcm2niix"),
            "-z",
            "y",
            "-b",
            "y",
            "-w",
            "2",
            "-d",
            "9",
            "-ba",
            "y",
            "-f",
            "data",
            "-o",
            targets["input_dir"].as_posix(),
            source.as_posix(),
        ]
    elif backend == "mrconvert":
        command = [
            _resolve_executable(config.mrconvert_executable, "mrconvert"),
            source.as_posix(),
            targets["dwi"].as_posix(),
            "-export_grad_fsl",
            targets["bvecs"].as_posix(),
            targets["bvals"].as_posix(),
            "-json_export",
            targets["metadata"].as_posix(),
        ]
        if config.force:
            command.append("-force")
    elif backend == "python_nrrd" and source_kind == "nrrd":
        command = None

    return {
        "kind": "slicerdsurfer_input_import_plan",
        "version": 1,
        "subject_id": config.subject_id,
        "source": config.dicom_series["source"] if config.dicom_series else source.as_posix(),
        **({"dicom_series": config.dicom_series} if config.dicom_series else {}),
        "source_kind": source_kind,
        "backend": backend,
        "output_kind": config.output_kind,
        "canonical_layout": {key: value.as_posix() for key, value in targets.items()},
        "command": command,
        "sidecars": {
            "bval": (config.bval_path or _sidecar_for(source, ".bval")).expanduser().as_posix()
            if source_kind == "nifti"
            else None,
            "bvec": (config.bvec_path or _sidecar_for(source, ".bvec")).expanduser().as_posix()
            if source_kind == "nifti"
            else None,
            "metadata": (config.metadata_path or _sidecar_for(source, ".json")).expanduser().as_posix()
            if source_kind == "nifti" or (source_kind == "nrrd" and config.metadata_path is not None)
            else None,
            "mask": config.mask_path.expanduser().as_posix() if config.mask_path else None,
        },
        "policy": (
            "External inputs are normalized into input/data.nii.gz, input/bvals, input/bvecs and optional input/dwi.json. "
            "The downstream pipeline continues to consume only the canonical subject-root layout."
        ),
    }


def _select_backend(
    source_kind: ImportSourceKind,
    backend: ImportBackend,
    output_kind: ImportOutputKind,
    *,
    dcm2niix_executable: Path | None = None,
) -> ImportBackend:
    if backend != "auto":
        return backend
    if source_kind == "canonical":
        return "copy"
    if source_kind == "nifti":
        return "copy"
    if source_kind == "dicom":
        return "dcm2niix"
    if source_kind == "nrrd":
        return "python_nrrd"
    raise ValueError(f"Unsupported source kind: {source_kind}")


def _path_signature(path: Path | None, *, hash_contents: bool = False) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            return None
        stat = resolved.stat()
    except OSError:
        return None
    signature = {"path": resolved.as_posix(), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    if hash_contents:
        from shared.dicom_input import _sha
        signature["sha256"] = _sha(resolved)
    return signature


def dicom_source_signature(folder: Path, series: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fingerprint scanner files in an import job, restricted to the selected series when provided.

    Stream file contents off the GUI thread so replacements with preserved timestamps are detected.
    """
    from shared.dicom_input import _inventory, _sha

    root = Path(folder).expanduser().resolve()
    if series is None:
        if not root.is_dir():
            raise FileNotFoundError(f"DICOM folder not found: {root}")
        entries = _inventory(root, hash_contents=True)
        series_uid = None
    else:
        entries = []
        for item in series.get("paths") or ():
            path = Path(item)
            stat = path.stat()  # a missing series file raises FileNotFoundError, as the import would
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                relative = path.as_posix()
            entries.append({"path": relative, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns),
                            "sha256": _sha(path)})
        entries.sort(key=lambda entry: entry["path"])
        series_uid = str(series.get("uid") or "")
    return _dicom_inventory_signature(root, entries, series_uid)


def _verify_dicom_source(config: InputImportConfig, signatures: Mapping[str, Any]) -> None:
    """Recheck the scanner directory before returning cached data or publishing a staged conversion."""
    origin = config.source
    current = None
    selected = config.dicom_series
    if selected:
        from shared.dicom_input import scan_series

        origin = Path(selected["source"]).expanduser().resolve()
        uid = selected["series_instance_uid"]
        current = next((entry for entry in scan_series(origin) if entry["uid"] == uid), None)
        paths = [origin / name for name in selected["instances"]]
        if (not current or len(current["paths"]) != len(paths) or set(current["paths"]) != set(paths)
                or (selected.get("study_instance_uid") and current["study_uid"] != selected["study_instance_uid"])):
            raise ValueError("Selected DICOM series changed since scanning; rescan the folder and select the series again.")
    expected = signatures["dicom"]
    if dicom_source_signature(origin, current if expected["series_uid"] else None) != expected:
        raise ValueError("DICOM source changed during import; rescan the folder before retrying.")


def _dicom_inventory_signature(root, entries, series_uid=None):
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":"))
    return {
        "folder": root.as_posix(),
        "series_uid": series_uid,
        "count": len(entries),
        "inventory_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def _import_source_signatures(
    config: InputImportConfig,
    source: Path,
    source_kind: ImportSourceKind,
) -> dict[str, Any] | None:
    if config.output_kind != "canonical-nifti":
        return None
    mask_sig = _path_signature(config.mask_path, hash_contents=True)
    if source_kind == "dicom":
        return {"dicom": dicom_source_signature(source), "mask": mask_sig}
    if source_kind == "canonical":
        src_input = source / "input" if (source / "input").is_dir() else source
        return {
            "dwi": _path_signature(src_input / "data.nii.gz"),
            "bvals": _path_signature(src_input / "bvals"),
            "bvecs": _path_signature(src_input / "bvecs"),
            "metadata": _path_signature(src_input / "dwi.json"),
            "mask": mask_sig if config.mask_path is not None else _path_signature(src_input / "nodif_brain_mask.nii.gz", hash_contents=True),
        }
    if source_kind == "nifti":
        bval = (config.bval_path or _sidecar_for(source, ".bval")).expanduser().resolve()
        bvec = (config.bvec_path or _sidecar_for(source, ".bvec")).expanduser().resolve()
        metadata = (config.metadata_path or _sidecar_for(source, ".json")).expanduser().resolve()
        return {
            "dwi": _path_signature(source),
            "bval": _path_signature(bval),
            "bvec": _path_signature(bvec),
            "metadata": _path_signature(metadata),
            "mask": mask_sig,
        }
    signatures = {
        "dwi": _path_signature(source),
        "mask": mask_sig,
    }
    if config.metadata_path is not None:
        signatures["metadata"] = _path_signature(config.metadata_path, hash_contents=True)
    data_file = _nhdr_data_file(source)
    if data_file is not None and (raw_sig := _path_signature(data_file)) is not None:
        signatures["raw"] = raw_sig
    return signatures


def _nhdr_data_file(header: Path) -> Path | None:
    """The single data file that an NHDR header names (relative to the header), else ``None``."""
    if header.suffix.lower() != ".nhdr":
        return None
    try:
        text = header.read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    match = re.search(r"^data\s*file\s*:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    if match is None:
        return None
    value = match.group(1).strip()
    if not value or value.upper().startswith("LIST") or "%" in value:
        return None
    path = Path(value)
    return path if path.is_absolute() else header.parent / path


def _output_signatures(targets: dict[str, Path], *, hash_contents: bool = False) -> dict[str, Any]:
    signatures = {
        key: _path_signature(targets[key], hash_contents=hash_contents)
        for key in ("dwi", "bvals", "bvecs", "metadata")
    }
    auto_mask_manifest = targets["mask"].with_name("nodif_brain_mask.manifest.json")
    signatures["mask"] = None if auto_mask_manifest.is_file() else _path_signature(targets["mask"], hash_contents=True)
    return signatures


# ----- D3: the subject folder follows the input identity ---------------------------------------------------------

INTENT_MARKER_NAME = "input_import_intent.json"
SUBJECT_SUFFIX_LIMIT = 99
_OPTIONAL_SIGNATURE_KEYS = frozenset({"metadata", "mask"})
_AUTO_DICOM_RECEIPT = "auto_dicom_import.json"  # shared.dicom_input.RECEIPT (automatic DICOM import)
# FE1: "Check environment dependencies" writes its reports here (relative to the subject root) before any import.
_ENVIRONMENT_SCAFFOLD = ("outputs", "00_run_metadata", "environment")


@dataclass(frozen=True)
class SubjectChoice:
    """The subject folder an import writes to, and why (``new``, ``same_input``, ``retry_same_input``,
    ``legacy_same_source``)."""

    subject_id: str
    subject_root: Path
    decision: str
    base_id: str

    def as_payload(self) -> dict[str, str]:
        return {"base_id": self.base_id, "subject_id": self.subject_id,
                "subject_root": self.subject_root.as_posix(), "decision": self.decision}


def input_identity(signatures: Mapping[str, Any] | None) -> dict[str, Any]:
    """The source signatures without the ``mask`` and ``raw`` entries: another mask for the same DWI is the same
    input, and so is another detached data file under the same NHDR header (FE2: the importer's reuse test still
    sees ``raw`` and converts again)."""
    return {key: value for key, value in (signatures or {}).items() if key not in {"mask", "raw"}}


def import_source_signatures(
    config: InputImportConfig,
    *,
    raw_path: Path | None = None,
    dicom_series: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The source signatures of one GUI import, computed from the user's real source.

    ``raw_path``: the file of the 'Detached data' tile (its stat signature is part of the input).
    ``dicom_series``: the chosen series of a DICOM tile import. A required file that does not exist raises
    ``FileNotFoundError`` before any subject folder is chosen. Lists a DICOM folder: run it in the import job.
    """
    source = config.source.expanduser().resolve()
    source_kind = config.source_kind if config.source_kind != "canonical" else detect_import_source_kind(source)
    if source_kind == "dicom" and dicom_series is not None:
        if config.output_kind != "canonical-nifti":
            raise ValueError("A subject folder can be chosen only for a canonical NIfTI import.")
        signatures: dict[str, Any] | None = {"dicom": dicom_source_signature(source, dicom_series),
                                             "mask": _path_signature(config.mask_path, hash_contents=True)}
    else:
        signatures = _import_source_signatures(config, source, source_kind)
    if signatures is None:
        raise ValueError("A subject folder can be chosen only for a canonical NIfTI import.")
    required: dict[str, Path] = {}
    if source_kind == "nifti":
        required = {
            "dwi": source,
            "bval": (config.bval_path or _sidecar_for(source, ".bval")).expanduser(),
            "bvec": (config.bvec_path or _sidecar_for(source, ".bvec")).expanduser(),
        }
    elif source_kind == "canonical":
        src_input = source / "input" if (source / "input").is_dir() else source
        required = {"dwi": src_input / "data.nii.gz", "bvals": src_input / "bvals", "bvecs": src_input / "bvecs"}
    elif source_kind == "nrrd":
        required = {"dwi": source}
    if raw_path is not None:
        signatures["raw"] = _path_signature(raw_path)
        required["raw"] = Path(raw_path)
    if config.mask_path is not None and signatures.get("mask") is None:
        required["mask"] = config.mask_path
    for key, path in required.items():
        if signatures.get(key) is None:
            raise FileNotFoundError(f"Input file not found: {path}")
    return signatures


def subject_root_rule(output_text: str, fallback_parent: str | Path) -> Callable[[str], Path]:
    """``root_for_id`` with the GUI rule: ``<Output Folder>/<ID>`` (resolved), else ``<fallback_parent>/<ID>``."""

    def root_for_id(subject_id: str) -> Path:
        from shared.io_layout import resolve_single_subject_workspace_root

        root = resolve_single_subject_workspace_root(output_text, subject_id)
        if root is not None:
            return root.expanduser().resolve()
        return Path(fallback_parent).expanduser() / subject_id

    return root_for_id


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _holds_data(folder: Path, marker: Path, scaffold: Path | None = None, *, in_scaffold: bool = False) -> bool:
    """True when ``folder`` holds anything but hidden entries, empty folders, the intent ``marker`` and the
    files at any depth below ``scaffold`` (the environment-check folder; a symlink there still counts)."""
    try:
        children = list(folder.iterdir())
    except OSError:
        return True  # unreadable: treat as data, never as unused
    for child in children:
        if child.name.startswith("."):
            continue
        if child.is_symlink():
            return True
        if child.is_dir():
            if _holds_data(child, marker, scaffold, in_scaffold=in_scaffold or child == scaffold):
                return True
            continue
        if in_scaffold or child == marker:
            continue
        return True
    return False


def _recorded_source(manifest: Mapping[str, Any]) -> str:
    """The source a legacy manifest names; the tile wrappers record the real source beside a temporary copy."""
    plan = manifest.get("plan") if isinstance(manifest.get("plan"), Mapping) else {}
    series = plan.get("dicom_series") if isinstance(plan.get("dicom_series"), Mapping) else {}
    detached = plan.get("detached_nrrd") if isinstance(plan.get("detached_nrrd"), Mapping) else {}
    return str(series.get("source") or detached.get("header") or plan.get("source") or "")


def _same_path(left: str, right: Path | str | None) -> bool:
    if not left or right is None:
        return False
    try:
        return Path(left).expanduser().resolve() == Path(right).expanduser().resolve()
    except OSError:
        return False


def _same_legacy_series(plan: Mapping[str, Any], identity: Mapping[str, Any]) -> bool:
    """A legacy DICOM series import matches only the same series: another series of the folder is another input."""
    recorded = plan.get("dicom_series") if isinstance(plan.get("dicom_series"), Mapping) else {}
    recorded_uid = str(recorded.get("series_instance_uid") or "")
    dicom = identity.get("dicom") if isinstance(identity.get("dicom"), Mapping) else {}
    current_uid = str(dicom.get("series_uid") or "")
    return not (recorded_uid or current_uid) or recorded_uid == current_uid


def _subject_root_decision(
    root: Path,
    identity: Mapping[str, Any],
    source: Path | None,
    source_kind: str | None,
) -> str | None:
    """Rules 1-4 of D3.2 for one candidate root; ``None`` means "not this input, try the next ID"."""
    if not root.exists() and not root.is_symlink():
        return "new"
    if not root.is_dir():
        return None
    input_dir = root / "input"
    if not _holds_data(root, input_dir / INTENT_MARKER_NAME, root.joinpath(*_ENVIRONMENT_SCAFFOLD)):
        return "new"
    if (input_dir / _AUTO_DICOM_RECEIPT).exists():
        return None  # automatically imported data: never overwritten by a tile import
    manifest = _read_json_object(input_dir / "input_import_manifest.json")
    if manifest is not None and manifest.get("status") == "completed":
        if "source_signatures" in manifest:
            saved = manifest.get("source_signatures")
            if isinstance(saved, Mapping) and input_identity(saved) == identity:
                return "same_input"
            return None
        plan = manifest.get("plan") if isinstance(manifest.get("plan"), Mapping) else {}
        if (source is not None and source_kind and plan.get("source_kind") == source_kind
                and _same_path(_recorded_source(manifest), source)
                and _same_legacy_series(plan, identity)):
            return "legacy_same_source"
        return None
    marker = _read_json_object(input_dir / INTENT_MARKER_NAME)
    if marker is not None and marker.get("identity") == identity:
        return "retry_same_input"
    return None


def choose_subject_for_source(
    base_id: str,
    root_for_id: Callable[[str], Path],
    signatures: Mapping[str, Any] | None,
    *,
    source: Path | None = None,
    source_kind: str | None = None,
) -> SubjectChoice:
    """D3.2: the subject ID and folder for this input: ``base``, ``base_2``, ... ``base_99``; the first match wins.

    ``source`` and ``source_kind`` are needed only for the legacy rule (a manifest made before signatures).
    The function creates nothing; it reads the candidate folders.
    """
    base = str(base_id or "").strip()
    if not base:
        raise ValueError("Enter a valid subject ID.")
    if not signatures:
        raise ValueError("The input has no signature; a subject folder cannot be chosen.")
    identity = input_identity(signatures)
    missing = [key for key, value in identity.items() if value is None and key not in _OPTIONAL_SIGNATURE_KEYS]
    if missing:
        raise FileNotFoundError("Input file not found: " + ", ".join(sorted(missing)))
    # JSON form, so the comparison with a saved manifest or marker is exact.
    identity = json.loads(json.dumps(identity))
    for index in range(1, SUBJECT_SUFFIX_LIMIT + 1):
        candidate = base if index == 1 else f"{base}_{index}"
        root = Path(root_for_id(candidate))
        decision = _subject_root_decision(root, identity, source, source_kind)
        if decision is not None:
            return SubjectChoice(subject_id=candidate, subject_root=root, decision=decision, base_id=base)
    raise ValueError(
        f"Subjects {base} to {base}_{SUBJECT_SUFFIX_LIMIT} already hold other data. "
        "Enter another Subject ID or choose another Output Folder."
    )


def _write_intent_marker(input_dir: Path, signatures: Mapping[str, Any]) -> None:
    marker = {
        "kind": "slicerdsurfer_input_import_intent",
        "version": 1,
        "identity": input_identity(signatures),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (input_dir / INTENT_MARKER_NAME).write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _same_resolved_path(left: Path, right: Path) -> bool:
    try:
        return left.expanduser().resolve() == right.expanduser().resolve()
    except OSError:
        return False


def _validate_optional_metadata(metadata_path: Path, *, explicit: bool) -> bool:
    if not metadata_path.is_file():
        if explicit:
            raise FileNotFoundError(f"Metadata sidecar not found: {metadata_path}")
        return False
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid JSON metadata sidecar {metadata_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Metadata sidecar {metadata_path} must contain a JSON object.")
    return True


def _validate_optional_mask(
    mask_path: Path,
    expected_shape_3d: tuple[int, int, int] | None = None,
    expected_affine: Any = None,
) -> None:
    resolved = mask_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Brain mask not found: {resolved}")
    import nibabel as nib
    import numpy as np

    try:
        mask_img = nib.load(str(resolved))
    except Exception as exc:
        raise ValueError(f"Unable to read brain mask {resolved}: {exc}") from exc
    if len(mask_img.shape) != 3 or not np.isfinite(mask_img.affine).all():
        raise ValueError(f"Brain mask must be a 3D NIfTI with a finite affine: {resolved}")
    if expected_shape_3d is not None and tuple(int(v) for v in mask_img.shape) != tuple(int(v) for v in expected_shape_3d):
        raise ValueError(
            f"Brain mask shape {mask_img.shape} does not match DWI spatial shape {expected_shape_3d}"
        )
    if expected_affine is not None and not np.allclose(mask_img.affine, expected_affine, rtol=0.0, atol=1e-3):
        raise ValueError(f"Brain mask affine does not match DWI affine: {resolved}")
    mask_arr = np.asanyarray(mask_img.dataobj)
    if not np.isfinite(mask_arr).all():
        raise ValueError(f"Brain mask contains non-finite values: {resolved}")


def _cleanup_stale_canonical_artifacts(
    targets: dict[str, Path],
    *,
    keep_metadata: bool,
    keep_mask: bool,
    protected_sources: set[Path] | None = None,
) -> None:
    protected = protected_sources or set()

    def _safe_unlink(path: Path) -> None:
        try:
            resolved = path.expanduser().resolve()
        except OSError:
            resolved = path
        if resolved in protected:
            return
        path.unlink(missing_ok=True)

    for legacy_name in ("data.nii", "data.bval", "data.bvec", "data.json"):
        _safe_unlink(targets["input_dir"] / legacy_name)
    if not keep_metadata:
        _safe_unlink(targets["metadata"])
    if not keep_mask:
        _safe_unlink(targets["mask"])
        _safe_unlink(targets["mask"].with_name("nodif_brain_mask.manifest.json"))


def _write_manifest_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temporary = Path(tmp_name)
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _rewrite_converter_command(
    command: list[str],
    backend: str,
    targets: dict[str, Path],
    staged_targets: dict[str, Path],
) -> list[str]:
    rewritten = list(command)
    if backend == "dcm2niix":
        idx = rewritten.index("-o")
        rewritten[idx + 1] = staged_targets["input_dir"].as_posix()
        return rewritten
    mapping = {
        targets["dwi"].as_posix(): staged_targets["dwi"].as_posix(),
        targets["bvals"].as_posix(): staged_targets["bvals"].as_posix(),
        targets["bvecs"].as_posix(): staged_targets["bvecs"].as_posix(),
        targets["metadata"].as_posix(): staged_targets["metadata"].as_posix(),
        str(targets["dwi"]): str(staged_targets["dwi"]),
        str(targets["bvals"]): str(staged_targets["bvals"]),
        str(targets["bvecs"]): str(staged_targets["bvecs"]),
        str(targets["metadata"]): str(staged_targets["metadata"]),
    }
    return [mapping.get(token, token) for token in rewritten]


def _validate_nifti_bundle(
    source: Path,
    bval: Path,
    bvec: Path,
    metadata: Path,
    *,
    explicit_metadata: bool,
    mask_path: Path | None,
    targets: dict[str, Path],
    force: bool,
) -> dict[str, Any]:
    """Validate an incoming NIfTI DWI + bval/bvec + optional metadata/mask without mutating targets."""
    import nibabel as nib
    import numpy as np
    from shared.diffusion_io import prepare_uncompressed_cache_target

    for required in (source, bval, bvec):
        if not required.is_file():
            raise FileNotFoundError(f"Input file not found: {required}")

    image = nib.load(str(source))
    if len(image.shape) != 4 or not np.isfinite(image.affine).all():
        raise ValueError("DWI must be a four-dimensional NIfTI with a finite affine")
    bval_bytes = bval.read_bytes()
    bvec_bytes = bvec.read_bytes()
    bval_has_bom = bval_bytes.startswith(b"\xef\xbb\xbf")
    bvec_has_bom = bvec_bytes.startswith(b"\xef\xbb\xbf")
    bval_raw = bval_bytes.decode("utf-8-sig")
    bvec_raw = bvec_bytes.decode("utf-8-sig")
    bvals = np.loadtxt(io.StringIO(bval_raw)).reshape(-1)
    bvecs = np.loadtxt(io.StringIO(bvec_raw), ndmin=2)
    bvecs_transposed = False
    if bvecs.ndim == 2 and bvals.size != 3 and bvecs.shape == (bvals.size, 3):
        bvecs = bvecs.T
        bvecs_transposed = True
    if bvals.size != image.shape[3] or bvecs.shape != (3, bvals.size):
        raise ValueError("Gradient count/shape does not match the DWI volumes (expected 3 x N bvecs)")
    if not np.isfinite(bvals).all() or not np.isfinite(bvecs).all():
        raise ValueError("Gradients contain non-finite values")
    has_metadata = _validate_optional_metadata(metadata, explicit=explicit_metadata)
    if mask_path is not None:
        _validate_optional_mask(mask_path, image.shape[:3], image.affine)
    target = targets["dwi"]
    for path in (target, targets["bvals"], targets["bvecs"]):
        if path.exists() and not force:
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    # Force voxel decoding in one sequential stream pass before committing anything, catching truncated data.
    staged_cache_nii: Path | None = None
    expected_cache_bytes = 0
    if isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)) and hasattr(image.dataobj, "offset"):
        offset = max(0, int(getattr(image.dataobj, "offset", 0)))
        expected_cache_bytes = (
            int(np.prod(image.shape, dtype=np.int64)) * int(image.get_data_dtype().itemsize) + offset
        )
        if source.name.lower().endswith(".nii.gz"):
            staged_cache_nii = prepare_uncompressed_cache_target(target, expected_cache_bytes)
        try:
            _validate_nifti_voxels_single_pass(image, source, tee_path=staged_cache_nii)
        except Exception:
            if staged_cache_nii is not None:
                staged_cache_nii.unlink(missing_ok=True)
            raise
    else:
        for index in range(image.shape[3]):
            if not np.isfinite(np.asanyarray(image.dataobj[..., index])).all():
                raise ValueError("DWI contains non-finite values")
    return {
        "source": source,
        "bval": bval,
        "bvec": bvec,
        "metadata": metadata,
        "has_metadata": has_metadata,
        "bval_raw": bval_raw,
        "bvec_raw": bvec_raw,
        "bval_has_bom": bval_has_bom,
        "bvec_has_bom": bvec_has_bom,
        "bvecs": bvecs,
        "bvecs_transposed": bvecs_transposed,
        "staged_cache_nii": staged_cache_nii,
        "expected_cache_bytes": expected_cache_bytes,
    }


def _publish_nifti_gz(source: Path, target: Path, *, force: bool) -> None:
    """Publish an independently readable gzip NIfTI without modifying the source."""
    import nibabel as nib

    if target.exists():
        try:
            if os.path.samefile(source, target):
                return
        except OSError:
            pass
        if not force:
            raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(suffix=".nii.gz", dir=target.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        if source.name.lower().endswith(".nii.gz"):
            if not _try_cow_clone(source, temporary):
                shutil.copyfile(source, temporary)
        elif source.suffix.lower() == ".nii":
            with source.open("rb") as src, gzip.open(temporary, "wb", compresslevel=1) as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
        else:
            nib.save(nib.load(str(source)), str(temporary))
        nib.load(str(temporary))
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _readable_mask_header(path: Path) -> bool:
    import nibabel as nib

    try:
        return len(nib.load(str(path)).shape) == 3
    except (OSError, ValueError, EOFError, nib.filebasedimages.ImageFileError):
        return False


def _cached_mask_matches(input_dir: Path, source: Path) -> bool:
    """Check an automatic import's optional mask against the standard import manifest."""
    published = input_dir / "nodif_brain_mask.nii.gz"
    if not _readable_mask_header(published):
        return False
    manifest = _read_json_object(input_dir / "input_import_manifest.json") or {}
    return ((manifest.get("source_signatures") or {}).get("mask") == _path_signature(source, hash_contents=True)
            and (manifest.get("output_signatures") or {}).get("mask") == _path_signature(published, hash_contents=True))


def _commit_validated_nifti_bundle(
    validated: dict[str, Any],
    targets: dict[str, Path],
    *,
    force: bool,
) -> None:
    from shared.diffusion_io import commit_predecoded_nifti_cache

    source: Path = validated["source"]
    target = targets["dwi"]
    staged_cache_nii: Path | None = validated["staged_cache_nii"]
    expected_cache_bytes: int = validated["expected_cache_bytes"]
    try:
        _publish_nifti_gz(source, target, force=force)
    except Exception:
        if staged_cache_nii is not None:
            staged_cache_nii.unlink(missing_ok=True)
        raise
    if staged_cache_nii is not None:
        commit_predecoded_nifti_cache(target, staged_cache_nii, expected_cache_bytes)
    if validated["bval_has_bom"]:
        _write_text_file(validated["bval_raw"], targets["bvals"], force=force)
    else:
        _copy_file(validated["bval"], targets["bvals"], force=force)
    if validated["bvecs_transposed"]:
        transposed_text = "\n".join(" ".join(f"{float(v):.15g}" for v in row) for row in validated["bvecs"]) + "\n"
        _write_text_file(transposed_text, targets["bvecs"], force=force)
    elif validated["bvec_has_bom"]:
        _write_text_file(validated["bvec_raw"], targets["bvecs"], force=force)
    else:
        _copy_file(validated["bvec"], targets["bvecs"], force=force)
    if validated["has_metadata"]:
        _copy_file(validated["metadata"], targets["metadata"], force=force)


def prepare_inputs(config: InputImportConfig) -> dict[str, Any]:
    """Prepare external inputs and write input/input_import_manifest.json."""

    started = time.monotonic()
    plan = build_import_plan(config)
    targets = _canonical_targets(config.subject_root.expanduser().resolve())
    source = config.source.expanduser().resolve()
    source_kind = plan["source_kind"]
    backend = plan["backend"]
    hash_outputs = source_kind == "dicom" and config.output_kind == "canonical-nifti"
    if source_kind == "nrrd" and config.metadata_path is not None and not config.dry_run:
        _validate_optional_metadata(config.metadata_path.expanduser(), explicit=True)
    if source_kind == "dicom" and config.dicom_series is None and not config.dry_run:
        from shared.dicom_input import scan_series
        series = scan_series(source)
        studies = {item["study_uid"] for item in series if item.get("study_uid")}
        if len(studies) > 1 or sum(item["hint"] == "diffusion_candidate" for item in series) > 1:
            raise ValueError("Multiple DICOM studies or diffusion acquisitions; select one original series "
                             "or pass --dicom-series-uid to the input preparation command.")
        if backend == "mrconvert":
            if len(series) > 1:
                raise ValueError(f"{backend} requires a single DICOM series directory or --dicom-series-uid.")
            if series:
                return import_dicom_series(replace(config, source=source, backend=backend), series[0])
        if backend == "dcm2niix" and any(len(path.relative_to(source).parts) > 10 for item in series for path in item["paths"]):
            raise ValueError("Deeply nested DICOM input; select the series in Slicer or use --dicom-series-uid.")
    source_sigs = None
    if not config.dry_run and config.output_kind == "canonical-nifti":
        source_sigs = (dict(config.source_signatures) if config.source_signatures is not None
                       else _import_source_signatures(config, source, source_kind))
    if not config.dry_run and config.force and source_sigs is not None and targets["manifest"].is_file():
        try:
            saved = json.loads(targets["manifest"].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = None
        if (
            isinstance(saved, dict)
            and saved.get("status") == "completed"
            and saved.get("source_signatures") == source_sigs
            and isinstance(saved.get("output_signatures"), dict)
            and (source_kind != "dicom" or (
                (saved.get("plan") or {}).get("backend") == backend
                and (saved["plan"].get("command") or [])[:1] == (plan["command"] or [])[:1]
            ))
            and saved.get("output_signatures") == _output_signatures(targets, hash_contents=hash_outputs)
            and (config.mask_path is None or _readable_mask_header(targets["mask"]))
            and (source_kind != "nrrd" or _nrrd_metadata_current(targets["input_dir"], source_sigs.get("metadata")))
            and (source_kind != "nrrd" or _nrrd_import_gradients_current(source, targets))
        ):
            if source_kind == "dicom":
                from shared.dicom_input import _validate_converted
                _verify_dicom_source(config, source_sigs)
                try:
                    _validate_converted(targets["input_dir"])
                except Exception:
                    targets["manifest"].unlink(missing_ok=True)
                    raise
            return {**saved, "status": "completed", "reused": True, "runtime_seconds": 0.0}
    if not config.dry_run and not config.force:
        if config.output_kind == 'compat-nrrd':
            candidates = (targets['compat_nrrd'], targets['compat_nrrd'].with_suffix('.raw.gz'))
        else:
            candidates = tuple(targets[key] for key in ('dwi', 'bvals', 'bvecs', 'metadata', 'mask'))
            candidates += tuple(targets['input_dir'] / name for name in ('data.bval', 'data.bvec', 'data.json'))
        conflicts = [path for path in candidates if path.exists() or path.is_symlink()]
        if conflicts:
            raise FileExistsError('Refusing to overwrite existing input files without --force: ' +
                                  ', '.join(path.as_posix() for path in conflicts))

    command_result: dict[str, Any] | None = None
    gradient_receipt: dict[str, Any] | None = None

    if config.dry_run:
        if backend == "python_nrrd":
            command_result = _convert_nrrd_to_fsl_python(source, targets, dry_run=True)
        elif backend != "copy":
            command = plan.get("command")
            if not command:
                raise ValueError(f"No import command was generated for backend={backend}.")
            command_result = _run(command, dry_run=True, cwd=None)
            if backend == "dcm2niix":
                plan["postprocess"] = _normalize_dcm2niix_outputs(targets["input_dir"], force=config.force, dry_run=True)
    elif backend == "copy":
        if source_kind == "canonical":
            src_input = source / "input" if (source / "input").is_dir() else source
            same_canonical = _same_resolved_path(src_input, targets["input_dir"])
            src_mask = (
                config.mask_path.expanduser().resolve()
                if config.mask_path is not None
                else (src_input / "nodif_brain_mask.nii.gz" if (src_input / "nodif_brain_mask.nii.gz").is_file() else None)
            )
            # Validate entire incoming canonical bundle BEFORE touching any existing file in targets["input_dir"].
            validated = _validate_nifti_bundle(
                src_input / "data.nii.gz",
                src_input / "bvals",
                src_input / "bvecs",
                src_input / "dwi.json",
                explicit_metadata=False,
                mask_path=src_mask,
                targets=targets,
                force=config.force,
            )
            try:
                targets["input_dir"].mkdir(parents=True, exist_ok=True)
                if source_sigs is not None:
                    _write_intent_marker(targets["input_dir"], source_sigs)
                _copy_canonical_source(source, targets, force=config.force, dry_run=False, copy_mask=config.mask_path is None)
                if config.mask_path is not None:
                    targets["mask"].with_name("nodif_brain_mask.manifest.json").unlink(missing_ok=True)
                    _publish_nifti_gz(config.mask_path.expanduser().resolve(), targets["mask"], force=config.force)
                elif not same_canonical and (src_input / "nodif_brain_mask.nii.gz").is_file():
                    targets["mask"].with_name("nodif_brain_mask.manifest.json").unlink(missing_ok=True)
                if config.force and not same_canonical:
                    protected = {p.resolve() for p in (
                        src_input / "data.nii.gz",
                        src_input / "bvals",
                        src_input / "bvecs",
                        src_input / "dwi.json",
                        src_mask,
                    ) if p is not None and p.exists()}
                    _cleanup_stale_canonical_artifacts(
                        targets,
                        keep_metadata=validated["has_metadata"],
                        keep_mask=src_mask is not None,
                        protected_sources=protected,
                    )
            finally:
                if validated["staged_cache_nii"] is not None:
                    validated["staged_cache_nii"].unlink(missing_ok=True)
        elif source_kind == "nifti":
            bval = (config.bval_path or _sidecar_for(source, ".bval")).expanduser().resolve()
            bvec = (config.bvec_path or _sidecar_for(source, ".bvec")).expanduser().resolve()
            metadata = (config.metadata_path or _sidecar_for(source, ".json")).expanduser().resolve()
            # Validate entire incoming NIfTI bundle BEFORE mutating or deleting ANY existing file.
            validated = _validate_nifti_bundle(
                source,
                bval,
                bvec,
                metadata,
                explicit_metadata=config.metadata_path is not None,
                mask_path=config.mask_path,
                targets=targets,
                force=config.force,
            )
            targets["input_dir"].mkdir(parents=True, exist_ok=True)
            if source_sigs is not None:
                # D3: written before committing files so an I/O error mid-commit retries in this folder.
                _write_intent_marker(targets["input_dir"], source_sigs)
            _commit_validated_nifti_bundle(validated, targets, force=config.force)
            if config.mask_path is not None:
                targets["mask"].with_name("nodif_brain_mask.manifest.json").unlink(missing_ok=True)
                _publish_nifti_gz(config.mask_path.expanduser().resolve(), targets["mask"], force=config.force)
            if config.force:
                protected = {p.resolve() for p in (source, bval, bvec, metadata, config.mask_path) if p is not None and p.exists()}
                _cleanup_stale_canonical_artifacts(
                    targets,
                    keep_metadata=validated["has_metadata"],
                    keep_mask=config.mask_path is not None,
                    protected_sources=protected,
                )
    else:
        command = plan.get("command")
        if backend != "python_nrrd" and not command:
            raise ValueError(f"No import command was generated for backend={backend}.")
        if config.mask_path is not None:
            _validate_optional_mask(config.mask_path)
        if config.output_kind == "canonical-nifti":
            has_existing_workspace = (
                targets["manifest"].is_file()
                or targets["dwi"].exists()
                or targets["mask"].exists()
            )
            targets["input_dir"].mkdir(parents=True, exist_ok=True)
            if source_sigs is not None and not has_existing_workspace:
                _write_intent_marker(targets["input_dir"], source_sigs)
            stage_ctx = (
                windows_ascii_temp_dir(prefix="imp_stage_")
                if needs_windows_ascii_staging(targets["input_dir"])
                else tempfile.TemporaryDirectory(prefix=".import-stage-", dir=targets["input_dir"])
            )
            with stage_ctx as stage_tmp:
                stage_dir = Path(stage_tmp)
                staged_targets = {
                    **targets,
                    "input_dir": stage_dir,
                    "dwi": stage_dir / "data.nii.gz",
                    "bvals": stage_dir / "bvals",
                    "bvecs": stage_dir / "bvecs",
                    "metadata": stage_dir / "dwi.json",
                }
                if backend == "python_nrrd" and source_kind == "nrrd":
                    command_result = _convert_nrrd_to_fsl_python(source, staged_targets, dry_run=False)
                else:
                    staged_command = _rewrite_converter_command(command, backend, targets, staged_targets)
                    cwd = stage_dir if backend == "dcm2niix" else None
                    command_result = _run(staged_command, dry_run=False, cwd=cwd)
                if backend == "dcm2niix":
                    plan["postprocess"] = _normalize_dcm2niix_outputs(stage_dir, force=True, dry_run=False)
                    # Record canonical postprocess paths for downstream consumers.
                    for action in plan["postprocess"]:
                        action["source"] = (targets["input_dir"] / Path(action["source"]).name).as_posix()
                        action["target"] = (targets["input_dir"] / Path(action["target"]).name).as_posix()
                if source_kind == "dicom":
                    from shared.dicom_input import _validate_converted
                    _validate_converted(stage_dir, canonicalize_vectors=True)
                    _verify_dicom_source(config, source_sigs)
                if config.mask_path is not None and staged_targets["dwi"].is_file():
                    import nibabel as nib

                    conv_img = nib.load(str(staged_targets["dwi"]))
                    _validate_optional_mask(config.mask_path, conv_img.shape[:3], conv_img.affine)
                if source_kind == "nrrd" and config.metadata_path is not None:
                    metadata = config.metadata_path.expanduser().resolve()
                    copy_file_atomic(metadata, staged_targets["metadata"])
                has_staged_metadata = staged_targets["metadata"].is_file()
                if has_staged_metadata:
                    _validate_optional_metadata(staged_targets["metadata"], explicit=False)
                # Staging and validation succeeded: now atomically commit to targets["input_dir"].
                if source_sigs is not None:
                    _write_intent_marker(targets["input_dir"], source_sigs)
                for key in ("dwi", "bvals", "bvecs"):
                    if staged_targets[key].is_file():
                        copy_file_atomic(staged_targets[key], targets[key])
                if has_staged_metadata:
                    copy_file_atomic(staged_targets["metadata"], targets["metadata"])
                if config.mask_path is not None:
                    targets["mask"].with_name("nodif_brain_mask.manifest.json").unlink(missing_ok=True)
                    _publish_nifti_gz(config.mask_path.expanduser().resolve(), targets["mask"], force=config.force)
                if config.force:
                    protected = {config.mask_path.expanduser().resolve()} if config.mask_path is not None else set()
                    if source_kind == "nrrd" and config.metadata_path is not None:
                        protected.add(config.metadata_path.expanduser().resolve())
                    _cleanup_stale_canonical_artifacts(
                        targets,
                        keep_metadata=has_staged_metadata,
                        keep_mask=config.mask_path is not None,
                        protected_sources=protected,
                    )
        else:
            targets["compat_nrrd"].parent.mkdir(parents=True, exist_ok=True)
            command_result = _run(command, dry_run=False, cwd=None)
            if config.mask_path is not None:
                targets["mask"].with_name("nodif_brain_mask.manifest.json").unlink(missing_ok=True)
                _publish_nifti_gz(config.mask_path.expanduser().resolve(), targets["mask"], force=config.force)

    manifest = {
        "kind": "slicerdsurfer_input_import_manifest",
        "version": 1,
        "status": "planned" if config.dry_run else "completed",
        "runtime_seconds": None if config.dry_run else time.monotonic() - started,
        "timing_scope": "Input preparation/conversion and file copies, excluding GUI and Slicer startup",
        "plan": plan,
        "command_result": command_result,
        "outputs": {
            "dwi": targets["dwi"].as_posix(),
            "bvals": targets["bvals"].as_posix(),
            "bvecs": targets["bvecs"].as_posix(),
            "metadata": targets["metadata"].as_posix() if (config.dry_run or targets["metadata"].exists()) else None,
            "mask": targets["mask"].as_posix() if targets["mask"].exists() or config.mask_path else None,
        },
        **({"source_signatures": source_sigs} if source_sigs is not None else {}),
        **({"gradient_frame": gradient_receipt} if gradient_receipt is not None else {}),
        **({"output_signatures": _output_signatures(targets, hash_contents=hash_outputs)} if not config.dry_run else {}),
    }
    if not config.dry_run:
        _write_manifest_atomic(targets["manifest"], manifest)
    return manifest


def _copy_canonical_source(source: Path, targets: dict[str, Path], *, force: bool, dry_run: bool,
                           copy_mask: bool = True) -> None:
    input_dir = source / "input" if (source / "input").is_dir() else source
    optional = {input_dir / "dwi.json": targets["metadata"]}
    if copy_mask:
        optional[input_dir / "nodif_brain_mask.nii.gz"] = targets["mask"]
    if dry_run:
        return
    _clone_or_copy_file(input_dir / "data.nii.gz", targets["dwi"], force=force)
    _copy_file(input_dir / "bvals", targets["bvals"], force=force)
    _copy_file(input_dir / "bvecs", targets["bvecs"], force=force)
    for src, dst in optional.items():
        if src.is_file():
            _copy_file(src, dst, force=force)


def _validate_nifti_voxels_single_pass(
    image,
    source: Path,
    *,
    tee_path: Path | None = None,
) -> None:
    """Decode the full 4D NIfTI payload in one sequential stream pass."""
    import numpy as np
    from shared.diffusion_io import open_fast_gzip_reader

    dtype = image.get_data_dtype()
    itemsize = int(dtype.itemsize)
    total_voxels = int(np.prod(image.shape, dtype=np.int64))
    expected_bytes = total_voxels * itemsize
    offset = max(0, int(getattr(image.dataobj, "offset", 0)))
    slope = getattr(image.dataobj, "slope", 1.0)
    inter = getattr(image.dataobj, "inter", 0.0)
    if (slope is not None and not np.isfinite(slope)) or (inter is not None and not np.isfinite(inter)):
        raise ValueError("DWI contains non-finite values")
    needs_float_check = dtype.kind in ("f", "c")
    elems_per_chunk = max(1, (8 * 1024 * 1024) // max(1, itemsize))
    chunk_bytes = elems_per_chunk * itemsize

    tee_fh = tee_path.open("wb") if tee_path is not None else None
    try:
        with open_fast_gzip_reader(source) as stream:
            remaining_skip = offset
            while remaining_skip > 0:
                skipped = stream.read(min(remaining_skip, 4 * 1024 * 1024))
                if not skipped:
                    raise EOFError("Truncated NIfTI header before voxel payload")
                if tee_fh is not None:
                    tee_fh.write(skipped)
                remaining_skip -= len(skipped)
            remaining = expected_bytes
            carry = b""
            while remaining > 0:
                buf = stream.read(min(remaining, chunk_bytes))
                if not buf:
                    raise EOFError("Truncated NIfTI voxel payload")
                if tee_fh is not None:
                    tee_fh.write(buf)
                remaining -= len(buf)
                if needs_float_check:
                    if carry:
                        buf = carry + buf
                        carry = b""
                    usable = (len(buf) // itemsize) * itemsize
                    if usable < len(buf):
                        carry = buf[usable:]
                        buf = buf[:usable]
                    if buf and not np.isfinite(np.frombuffer(buf, dtype=dtype)).all():
                        raise ValueError("DWI contains non-finite values")
            if carry:
                raise EOFError("Unaligned NIfTI voxel payload")
            while True:
                tail = stream.read(1024 * 1024)
                if not tail:
                    break
                if tee_fh is not None:
                    tee_fh.write(tail)
    finally:
        if tee_fh is not None:
            tee_fh.close()


def _copy_nifti_source(
    source: Path,
    targets: dict[str, Path],
    config: InputImportConfig,
    *,
    force: bool,
    dry_run: bool,
) -> None:
    bval = (config.bval_path or _sidecar_for(source, ".bval")).expanduser().resolve()
    bvec = (config.bvec_path or _sidecar_for(source, ".bvec")).expanduser().resolve()
    metadata = (config.metadata_path or _sidecar_for(source, ".json")).expanduser().resolve()
    if dry_run:
        return
    validated = _validate_nifti_bundle(
        source,
        bval,
        bvec,
        metadata,
        explicit_metadata=config.metadata_path is not None,
        mask_path=config.mask_path,
        targets=targets,
        force=force,
    )
    _commit_validated_nifti_bundle(validated, targets, force=force)
    if force and not validated["has_metadata"]:
        if not _same_resolved_path(metadata, targets["metadata"]):
            targets["metadata"].unlink(missing_ok=True)


def import_dicom_series(config: InputImportConfig, series: Mapping[str, Any]) -> dict[str, Any]:
    """Convert only the chosen DICOM series using the standalone input importer."""
    from dataclasses import replace

    from shared.dicom_input import converter_path

    if config.backend == "auto" and config.dcm2niix_executable is not None:
        config = replace(config, backend="dcm2niix")
    elif config.backend == "auto":
        backend, executable = converter_path()
        config = replace(
            config,
            backend=backend,
            dcm2niix_executable=executable if backend == "dcm2niix" else None,
        )
    signatures = config.source_signatures
    if signatures is None and not config.dry_run and config.output_kind == "canonical-nifti":
        signatures = import_source_signatures(config, dicom_series=series)
    with windows_ascii_temp_dir(prefix="dspace-series-") as staged:
        to_copy = []
        paths_to_stage = () if config.dry_run else series["paths"]
        for index, original in enumerate(paths_to_stage):
            target = staged / f"{index:08d}.dcm"
            try:
                os.link(original, target)
            except OSError:
                to_copy.append((original, target))
        if to_copy:
            import errno

            needed = sum(Path(src).stat().st_size for src, _ in to_copy)
            free = shutil.disk_usage(staged).free
            if free < needed:
                need_mib = needed / (1024 * 1024)
                free_mib = free / (1024 * 1024)
                raise OSError(
                    errno.ENOSPC,
                    f"Not enough free space in temporary staging folder {staged} to copy {len(to_copy)} DICOM file(s) "
                    f"(needs {need_mib:.1f} MiB, available {free_mib:.1f} MiB).",
                )
            for original, target in to_copy:
                shutil.copyfile(original, target)
        provenance = {
            "source": str(config.source),
            "series_instance_uid": series["uid"],
            "study_instance_uid": series.get("study_uid"),
            "instances": [str(path.relative_to(config.source)) for path in series["paths"]],
        }
        return prepare_inputs(replace(config, source=staged, source_signatures=signatures, dicom_series=provenance))


def import_detached_nrrd(config: InputImportConfig, raw: Path) -> dict[str, Any]:
    """Use the selected detached data with a temporary copy of the NHDR."""
    from dataclasses import replace
    from tempfile import TemporaryDirectory

    if config.source.suffix.lower() != ".nhdr" or not raw.is_file():
        raise ValueError("Select an NHDR header and an existing detached data file.")
    header = config.source.read_text(encoding="ascii")
    pattern = r"^data\s*file\s*:\s*(.+)$"
    match = re.search(pattern, header, re.IGNORECASE | re.MULTILINE)
    if match is None or match.group(1).upper().startswith("LIST") or "%" in match.group(1):
        raise ValueError("A single detached data file is required for this header override.")
    signatures = config.source_signatures
    if signatures is None and not config.dry_run and config.output_kind == "canonical-nifti":
        signatures = import_source_signatures(config, raw_path=raw)
    with TemporaryDirectory(prefix="dspace-nhdr-") as temporary:
        staged = Path(temporary) / config.source.name
        header = re.sub(pattern, lambda _: f"data file: {raw.as_posix()}", header, count=1, flags=re.IGNORECASE | re.MULTILINE)
        try:
            header.encode("ascii")
        except UnicodeEncodeError:
            raise ValueError(
                f"Detached NRRD header files require an ASCII-only data file path. Data file: {raw.as_posix()}"
            ) from None
        staged.write_text(header, encoding="ascii", newline="\n")
        manifest = prepare_inputs(replace(config, source=staged, source_signatures=signatures))
    if manifest.get("reused"):
        return manifest
    manifest["plan"]["detached_nrrd"] = {"header": str(config.source), "data": str(raw)}
    if not config.dry_run:
        (config.subject_root / "input" / "input_import_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return manifest
