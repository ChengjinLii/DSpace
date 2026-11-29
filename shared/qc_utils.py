"""Standalone artifact fingerprinting, QC status classification, and FreeSurfer LUT helpers."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Optional

FREESURFER_LUT = Path(__file__).resolve().parents[1] / "anatomy/parcellation/conversion/data/FreeSurferColorLUT.txt"

_ARTIFACT_FULL_HASH_MAX_BYTES = 32 * 1024 * 1024
_ARTIFACT_SAMPLE_CHUNK_BYTES = 64 * 1024


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_sha256_file(path: Path, size: int) -> str:
    digest = hashlib.sha256()
    digest.update(f"size:{size}:".encode("ascii"))
    chunk = _ARTIFACT_SAMPLE_CHUNK_BYTES
    with path.open("rb") as stream:
        digest.update(stream.read(chunk))
        if size > chunk * 2:
            mid = max(chunk, (size - chunk) // 2)
            stream.seek(mid)
            digest.update(stream.read(chunk))
        if size > chunk:
            stream.seek(max(0, size - chunk))
            digest.update(stream.read(chunk))
    return digest.hexdigest()


def compute_artifact_fingerprint(path: Path | str, *, run_id: Optional[str] = None) -> dict[str, Any]:
    """Build a lightweight integrity fingerprint for an output or QC file without copying data."""
    target = Path(path).expanduser()
    try:
        resolved = target.resolve()
    except OSError:
        resolved = target
    stat = target.stat()
    size = int(stat.st_size)
    record: dict[str, Any] = {
        "path": resolved.as_posix(),
        "size": size,
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if run_id is not None:
        record["run_id"] = str(run_id)
    if size <= _ARTIFACT_FULL_HASH_MAX_BYTES:
        record["sha256"] = _sha256_file(target)
    else:
        record["sample_sha256"] = _sample_sha256_file(target, size)
    return record


def _lookup_artifact_fingerprint(fingerprints: Any, path: Path | str) -> Optional[dict[str, Any]]:
    if not isinstance(fingerprints, dict):
        return None
    target = Path(path).expanduser()
    candidates = [str(path), target.as_posix()]
    try:
        candidates.append(target.resolve().as_posix())
    except OSError:
        pass
    for key in candidates:
        entry = fingerprints.get(key)
        if isinstance(entry, dict):
            return entry
    norm = os.path.normcase(target.as_posix())
    for key, entry in fingerprints.items():
        if isinstance(entry, dict) and os.path.normcase(str(key).replace("\\", "/")) == norm:
            return entry
    return None


def artifact_fingerprint_matches(record: Any, path: Path | str) -> bool:
    if not isinstance(record, dict):
        return False
    target = Path(path).expanduser()
    if not target.is_file():
        return False
    try:
        stat = target.stat()
    except OSError:
        return False
    if "size" in record:
        try:
            if int(record["size"]) != int(stat.st_size):
                return False
        except (TypeError, ValueError):
            return False
    recorded_sha = record.get("sha256")
    if isinstance(recorded_sha, str) and recorded_sha:
        try:
            return _sha256_file(target) == recorded_sha
        except OSError:
            return False
    recorded_sample = record.get("sample_sha256")
    if isinstance(recorded_sample, str) and recorded_sample:
        try:
            if "mtime_ns" in record and int(record["mtime_ns"]) != int(stat.st_mtime_ns):
                return False
            return _sample_sha256_file(target, int(stat.st_size)) == recorded_sample
        except (OSError, TypeError, ValueError):
            return False
    try:
        return int(record.get("mtime_ns", -1)) == int(stat.st_mtime_ns)
    except (TypeError, ValueError):
        return False


def _iter_manifest_path_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_manifest_path_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_manifest_path_strings(item)


def build_manifest_artifact_fingerprints(
    manifest: dict[str, Any],
    *,
    run_id: Optional[str] = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Collect lightweight integrity fingerprints for every output and QC/manifest file referenced by ``manifest``."""
    output_fps: dict[str, dict[str, Any]] = {}
    qc_fps: dict[str, dict[str, Any]] = {}

    def _record_into(target_map: dict[str, dict[str, Any]], raw_path: Any, *, key_name: str = "") -> None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute() or candidate.is_dir():
            return
        if not candidate.exists() and key_name.lower().endswith("_dir"):
            return
        try:
            key = candidate.resolve().as_posix()
        except OSError:
            key = candidate.as_posix()
        if key not in target_map:
            try:
                target_map[key] = compute_artifact_fingerprint(candidate, run_id=run_id)
            except OSError:
                pass

    for task in manifest.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        outputs = task.get("outputs") or {}
        if isinstance(outputs, dict):
            for out_key, out_val in outputs.items():
                for raw in _iter_manifest_path_strings(out_val):
                    _record_into(output_fps, raw, key_name=str(out_key))
            for qc_key in ("qc", "qc_path", "manifest", "manifest_path"):
                if isinstance(outputs.get(qc_key), str):
                    _record_into(qc_fps, outputs[qc_key], key_name=qc_key)
        for meta_key in ("qc_path", "manifest_path"):
            _record_into(qc_fps, task.get(meta_key), key_name=meta_key)

    _record_into(output_fps, manifest.get("brain_mask_path"), key_name="brain_mask_path")
    return output_fps, qc_fps


def record_qc_state(record: dict[str, Any]) -> str:
    """Explicit failure wins over a stale or contradictory pass flag."""
    status = str(record.get("status") or "").strip().lower()
    checks = record.get("checks")
    failed_check = (
        any(value is False for value in checks.values())
        if isinstance(checks, dict)
        else any(isinstance(value, dict) and value.get("passed") is False for value in checks)
        if isinstance(checks, list)
        else False
    )
    if (
        record.get("kind") == "wmql_bundle_segmentation_qc"
        and record.get("version") == 6
        and (record.get("official_multibundle") is True or record.get("coverage_report_mode") is True)
        and status == "completed"
        and record.get("execution_passed") is True
        and record.get("output_integrity_passed") is True
        and not failed_check
        and not record.get("error")
        and record.get("bundle_assessment", {}).get("bundles")
        and record.get("automatic_qc_passed") is False
    ):
        return "warning"
    if (
        status in {"fail", "failed", "partial_failed", "error"}
        or record.get("automatic_qc_passed") is False
        or failed_check
        or record.get("error")
    ):
        return "failed"
    if status == "warning" or record.get("sampling_warnings"):
        return "warning"
    if record.get("automatic_qc_passed") is True:
        return "passed"
    return status or "unavailable"
