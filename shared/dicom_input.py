"""Conservative, transactional normalization of an explicitly selected DICOM root."""

import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import tempfile

from shared.external_process import rename_with_retry

REQUIRED = ("data.nii.gz", "bvals", "bvecs")
RECEIPT = "auto_dicom_import.json"
IGNORED = {".git", "cache", "outputs", "__pycache__"}


def _read_series_header(path, tags):
    import pydicom
    from pydicom.errors import InvalidDicomError

    try:
        return pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags)
    except InvalidDicomError:
        # Some scanners export a raw dataset without the Part 10 preamble.
        # Only retry likely dataset files and require both identifying UIDs.
        if path.suffix.lower() not in {".dcm", ".ima", ""}:
            return None
        with path.open("rb") as stream:
            if stream.read(2) not in {b"\x02\x00", b"\x08\x00", b"\x00\x02", b"\x00\x08"}:
                return None
        header = pydicom.dcmread(path, force=True, stop_before_pixels=True, specific_tags=tags)
        if header.get("SOPClassUID") and header.get("SeriesInstanceUID"):
            return header
        return None


def _dicom_file(path):
    if path.is_symlink() or not path.is_file():
        return False
    try:
        with path.open("rb") as stream:
            if stream.read(132)[128:] == b"DICM":
                return True
        if path.suffix.lower() not in {".dcm", ".ima", ""}:
            return False
        return _read_series_header(path, ["SOPClassUID", "SeriesInstanceUID"]) is not None
    except Exception:
        return False


def _files(root, max_folders=None):
    for index, (folder, directories, names) in enumerate(os.walk(root, followlinks=False)):
        if max_folders is not None and index >= max_folders:
            return
        directories[:] = sorted(name for name in directories if name not in IGNORED and
                                not name.startswith(".dds-dicom-") and not (Path(folder) / name).is_symlink())
        if Path(folder) == root:
            directories[:] = [name for name in directories if not (
                name == "input" and all((root / "input" / file).is_file() for file in REQUIRED))]
        for name in sorted(names):
            if name.upper() == "DICOMDIR":
                continue
            path = Path(folder) / name
            if path.suffix.lower() not in {".json", ".txt", ".log", ".csv", ".gz", ".nii", ".nrrd", ".nhdr", ".bval", ".bvec"} and not path.is_symlink():
                yield path


def _series_hint(header):
    """Advisory only. Directional gradients are checked after conversion."""
    words = set(re.findall(r"[A-Z0-9]+", " ".join(str(header.get(key, "")) for key in
                ("ImageType", "SeriesDescription", "ProtocolName")).upper()))
    if words.intersection({"ADC", "TRACEW", "FA", "COLORFA", "LOCALIZER", "SCOUT"}):
        return "map_or_localizer"
    if ("DiffusionBValue" in header or "MRDiffusionSequence" in header
            or words.intersection({"DIFFUSION", "DIFF", "DTI", "DWI", "HARDI", "DKI"})):
        return "diffusion_candidate"
    return "unclassified"


def scan_series(root):
    """Read DICOM headers and group instance paths by Series Instance UID."""
    tags = ["StudyInstanceUID", "SeriesInstanceUID", "SOPClassUID", "SeriesDescription", "SeriesNumber", "ImageType",
            "ProtocolName", "AcquisitionTime", "NumberOfFrames", "DiffusionBValue", "MRDiffusionSequence"]
    series = {}
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"DICOM source is not a directory: {root}")
    for path in _files(root):
        header = _read_series_header(path, tags)
        if header is None:
            continue
        uid = str(header.get("SeriesInstanceUID") or "")
        if not uid:
            continue
        entry = series.setdefault(uid, {
            "uid": uid,
            "study_uid": str(header.get("StudyInstanceUID") or ""),
            "description": str(header.get("SeriesDescription") or header.get("ProtocolName") or uid),
            "number": str(header.get("SeriesNumber") or ""),
            "acquisition_time": str(header.get("AcquisitionTime") or ""),
            "hint": "unclassified",
            "frames": 0,
            "paths": [],
        })
        hint = _series_hint(header)
        if hint == "diffusion_candidate" or entry["hint"] == "unclassified":
            entry["hint"] = hint
        entry["frames"] += int(header.get("NumberOfFrames") or 1)
        entry["paths"].append(path)
    ranks = {"diffusion_candidate": 0, "unclassified": 1, "map_or_localizer": 2}
    return tuple(sorted(series.values(), key=lambda item: (ranks[item["hint"]],
                        int(item["number"]) if item["number"].isdigit() else 0, item["uid"])))


def is_dicom_root(root):
    root = Path(root).expanduser()
    if not root.is_dir() or all((root / "input" / name).is_file() for name in REQUIRED):
        return False
    for index, path in enumerate(_files(root, max_folders=256)):
        if index >= 2048:
            break
        if _dicom_file(path):
            return True
    return False


def _inventory(root):
    return [{"path": path.relative_to(root).as_posix(), "size": path.stat().st_size,
             "mtime_ns": path.stat().st_mtime_ns} for path in _files(root) if _dicom_file(path)]


def _sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def converter_path(explicit=None):
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError("Configured DICOM converter is not executable: " + str(path))
        return "dcm2niix", path
    from shared.input_import import find_dcm2niix

    found = find_dcm2niix()
    if found:
        return "dcm2niix", Path(found)
    raise FileNotFoundError("DICOM input requires dcm2niix on PATH or via the dcm2niix Python package.")


def _validate_converted(folder, *, canonicalize_vectors=False):
    import nibabel as nib
    import numpy as np
    from shared.input_import import _validate_nifti_voxels_single_pass

    if not all((folder / name).is_file() for name in REQUIRED):
        raise ValueError("DICOM conversion requires a 4D DWI and both b-values and gradient vectors.")
    image = nib.load(folder / "data.nii.gz")
    bvals, bvecs = (np.loadtxt(folder / name) for name in ("bvals", "bvecs"))
    if (len(image.shape) != 4 or image.shape[3] < 2 or bvals.ndim != 1 or bvals.size != image.shape[3] or
            bvecs.shape not in {(3, image.shape[3]), (image.shape[3], 3)} or
            not np.isfinite(image.affine).all() or not np.isfinite(bvals).all() or
            not np.isfinite(bvecs).all() or np.any(bvals < 0)):
        raise ValueError("Converted DWI geometry/volume count and finite bvals/bvecs do not agree")
    bvals = bvals.reshape(-1)
    vectors = bvecs if bvecs.shape == (3, bvals.size) else bvecs.T
    norms = np.linalg.norm(vectors, axis=0)
    if not np.any((bvals > 0) & (norms > 0)):
        raise ValueError("No directional diffusion volumes found; select the original DWI, not an ADC map or b0-only series.")
    if np.any((bvals > 50) & ((norms < 0.5) | (norms > 1.5))):
        raise ValueError("Diffusion-weighted volumes have missing or invalid gradient vectors; check the original directional series.")
    _validate_nifti_voxels_single_pass(image, folder / "data.nii.gz")
    if canonicalize_vectors and bvecs.shape != (3, bvals.size):
        np.savetxt(folder / "bvecs", vectors, fmt="%.17g")


def prepare_dicom_root(root, subject_id, *, dcm2niix=None, log=None, target_root=None):
    root = Path(root).expanduser().resolve()
    dest_root = Path(target_root).expanduser().resolve() if target_root is not None else root
    target = dest_root / "input"
    receipt = target / RECEIPT
    if receipt.is_file():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if saved.get("kind") != "slicerdsurfer_auto_dicom_input" or saved.get("source_inventory") != _inventory(root):
            raise ValueError("DICOM source changed after conversion; preserve the old input and use a new subject root")
        if (not set(REQUIRED) <= set(saved.get("output_sha256", {})) or
                any(Path(name).name != name for name in saved["output_sha256"])):
            raise ValueError("Incomplete or unsafe DICOM conversion receipt")
        if any((target / name).is_symlink() or not (target / name).is_file() or _sha(target / name) != digest
               for name, digest in saved["output_sha256"].items()):
            raise ValueError("Previously converted DICOM input changed; refusing to reuse it")
        return saved
    if not is_dicom_root(root):
        return None
    if target.exists() or target.is_symlink():
        raise FileExistsError("DICOM import will not replace an existing input directory: " + str(target))
    dest_root.mkdir(parents=True, exist_ok=True)
    original = _inventory(root)
    backend, executable = converter_path(dcm2niix)
    if log:
        log("[Input] Converting DICOM using " + backend + "; original files remain unchanged")
    from shared.input_import import InputImportConfig, prepare_inputs
    with tempfile.TemporaryDirectory(prefix=".dds-dicom-", dir=dest_root) as temporary:
        staging = Path(temporary)
        result = prepare_inputs(InputImportConfig(source=root, subject_root=staging, subject_id=subject_id,
            source_kind="dicom", backend=backend,
            dcm2niix_executable=executable if backend == "dcm2niix" else None))
        prepared = staging / "input"
        if _inventory(root) != original:
            raise ValueError("DICOM source changed during conversion; prepared input was not published")
        result["plan"]["subject_root"] = str(dest_root)
        result["plan"]["canonical_layout"] = {key: str(dest_root / Path(value).relative_to(staging))
                                              for key, value in result["plan"]["canonical_layout"].items()}
        result["outputs"] = {key: str(dest_root / Path(value).relative_to(staging)) if value else None
                             for key, value in result["outputs"].items()}
        (prepared / "input_import_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        record = {"kind": "slicerdsurfer_auto_dicom_input", "status": "completed", "backend": backend,
                  "source_inventory": original, "output_sha256": {
                      path.name: _sha(path) for path in prepared.iterdir() if path.is_file()},
                  "runtime_seconds": result["runtime_seconds"]}
        (prepared / RECEIPT).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if target.exists() or target.is_symlink():
            raise FileExistsError("Input directory appeared during conversion; refusing to replace it")
        rename_with_retry(prepared, target)
    return record
