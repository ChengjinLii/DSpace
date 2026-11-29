"""MRtrix3 CSD/FOD/ACT tractography backend.

The implementation intentionally treats MRtrix3 as an external backend. It
records dependency status and the exact command chain in dry-run mode, then runs
the same commands when ``execute=True`` and MRtrix3 is available on PATH.
"""

from __future__ import annotations

from shared.cohort_schedule import scheduled_stage

from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Callable, Optional

from shared.external_process import (
    managed_tool_environment,
    native_arm64_argv,
    resolve_external_command,
    subprocess_no_window_kwargs,
)


SEEDING_MODES = ("dynamic", "gmwmi")
CSD_ACT_MANIFEST_VERSION = 3

REQUIRED_MRTRIX_COMMANDS = (
    "mrconvert",
    "dwi2response",
    "dwi2fod",
    "mtnormalise",
    "tckgen",
    "tcksift2",
)


@dataclass(frozen=True)
class CSDActConfig:
    subject_id: str
    dwi_path: Path
    bval_path: Path
    bvec_path: Path
    mask_path: Path
    five_tt_path: Path
    gmwmi_path: Path
    output_dir: Path
    tractogram_dir: Optional[Path] = None
    algorithm: str = "iFOD2"
    select_streamlines: int = 1_000_000
    min_length_mm: float = 10.0
    max_length_mm: float = 250.0
    step_size_mm: Optional[float] = None
    cutoff: Optional[float] = None
    # Seed for MRtrix3's RNG (exported as MRTRIX_RNG_SEED). None = unseeded.
    random_seed: Optional[int] = None
    # "dynamic" (default): -seed_dynamic on the normalised WM FOD (SIFT-style
    # seeding; far less short-streamline bias than GMWMI seeding).
    # "gmwmi": -seed_gmwmi on the 5tt2gmwmi interface image.
    seeding: str = "dynamic"
    # MRtrix3 "-nthreads" for tcksift2, and for tckgen when unseeded (None =
    # MRtrix default). When random_seed is set, tckgen is always pinned to
    # "-nthreads 0" (single-threaded): that is the only configuration in which
    # a seeded tckgen run is bit-reproducible, because multi-threaded tckgen
    # consumes the RNG stream in a run-dependent order (verified 2026-09-26 on
    # HCP 100307: identical streamline data, only the header timestamp
    # differs). The manifest's "reproducibility" block records the outcome.
    nthreads: Optional[int] = None
    use_sift2: bool = True
    # DWI the anatomy (DDSeg/DDParcel -> 5TT) was derived from. When set, it
    # must be the CSD DWI unless allow_anatomy_space_mismatch is True.
    anatomy_source_dwi: Optional[Path] = None
    allow_anatomy_space_mismatch: bool = False
    act_prep_qc_path: Optional[Path] = None
    export_trk: bool = False
    export_vtk: bool = False
    mrtrix_bin_dir: Optional[Path] = None
    reuse_prepared_fod: bool = True
    execute: bool = False


@dataclass(frozen=True)
class CSDActResult:
    subject_id: str
    output_dir: Path
    wm_fod_path: Path
    wm_fod_norm_path: Path
    tractogram_path: Path
    tractogram_trk_path: Optional[Path]
    tractogram_vtk_path: Optional[Path]
    sift2_weights_path: Optional[Path]
    manifest_path: Path
    qc_path: Path
    commands: tuple[tuple[str, ...], ...]
    backend_status: dict[str, object]
    executed: bool
    return_code: Optional[int] = None


def _emit(message: str, log: Optional[Callable[[str], None]] = None) -> None:
    if log:
        log(message)


@contextmanager
def _timed_step(records, name, persist, command=None):
    """Persist partial progress without changing the command or its RNG state."""
    entry = {'step': name, 'index': len(records), 'status': 'running',
             'started_at': datetime.now(timezone.utc).isoformat(),
             'command': list(command) if command is not None else None}
    records.append(entry)
    started = time.monotonic()
    persist()
    try:
        yield entry
    except BaseException as exc:
        entry.update(status='failed', error=str(exc), return_code=getattr(exc, 'returncode', None))
        raise
    else:
        if entry['status'] == 'running':
            entry['status'] = 'completed'
    finally:
        entry.update(elapsed_seconds=time.monotonic() - started,
                     ended_at=datetime.now(timezone.utc).isoformat())
        persist()


def _file_info(path: Path) -> dict[str, object]:
    from shared.cache_reuse import ALWAYS_HASH_MAX_BYTES, sha256_file

    expanded = path.expanduser()
    if not expanded.exists():
        return {"path": expanded.as_posix(), "exists": False}
    stat = expanded.stat()
    record: dict[str, object] = {
        "path": expanded.resolve().as_posix(),
        "exists": True,
        "is_file": expanded.is_file(),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if expanded.is_file() and stat.st_size <= ALWAYS_HASH_MAX_BYTES:
        record["sha256"] = sha256_file(expanded)
    return record


def _resolve_command(name: str, bin_dir: Optional[Path] = None) -> Optional[str]:
    return resolve_external_command(name, bin_dir)


def _mrtrix_csd_invocation(command: tuple[str, ...], env: dict[str, str]) -> tuple[tuple[str, ...], dict[str, str]]:
    script = Path(command[0])
    if script.name.lower() not in {"dwi2response", "5ttgen"}:
        # C6/D8: a universal MRtrix binary runs natively when Slicer itself runs under Rosetta.
        return tuple(native_arm64_argv(command, env)), env

    # The native MRtrix package ships dwi2response and 5ttgen as Python scripts.
    # The WSL bridge is an executable and continues to launch directly.
    library = script.resolve().parent.parent / "lib"
    if sys.platform != "win32" and not (library / "mrtrix3" / "__init__.py").is_file():
        return tuple(native_arm64_argv(command, env)), env
    if not (library / "mrtrix3" / "__init__.py").is_file():
        raise RuntimeError(f"Native MRtrix Python package is missing from {library}")
    python = Path(sys.executable).resolve()
    if not python.is_file():
        raise RuntimeError("Native dwi2response requires an installed Python interpreter.")
    if sys.platform == "darwin":
        from shared.external_process import ARM64_EXEC_DISABLE_ENV, process_is_translated

        disabled = any(
            str(src.get(ARM64_EXEC_DISABLE_ENV, "")).strip().lower() in {"1", "true", "yes", "on"}
            for src in (os.environ, env or {})
        )
        shim_dir = Path(__file__).resolve().parent / "_arm64_child_shim"
        if (
            not disabled
            and os.path.exists("/usr/bin/arch")
            and (shim_dir / "sitecustomize.py").is_file()
            and process_is_translated()
        ):
            # Omit -S so site.py loads sitecustomize.py, launching universal MRtrix child binaries
            # (dwiextract, amp2response, mrmath, etc.) natively as arm64 instead of Rosetta x86_64.
            py_path = f"{shim_dir}{os.pathsep}{library}"
            return (str(python), "-B", *command), dict(env, PYTHONPATH=py_path)
    return (str(python), "-B", "-S", *command), dict(env, PYTHONPATH=str(library))


def inspect_mrtrix_csd_backend(
    bin_dir: Optional[Path] = None,
    *,
    require_tckconvert: bool = False,
) -> dict[str, object]:
    commands: dict[str, Optional[str]] = {}
    missing: list[str] = []
    required_commands = (*REQUIRED_MRTRIX_COMMANDS, "tckconvert") if require_tckconvert else REQUIRED_MRTRIX_COMMANDS
    for command in required_commands:
        resolved = _resolve_command(command, bin_dir)
        commands[command] = resolved
        if resolved is None:
            missing.append(command)
    return {
        "name": "mrtrix3",
        "bin_dir": bin_dir.expanduser().resolve().as_posix() if bin_dir is not None else None,
        "available": not missing,
        "commands": commands,
        "missing_commands": missing,
    }


def _cmd(name: str, bin_dir: Optional[Path] = None) -> str:
    return _resolve_command(name, bin_dir) or name


def _validate_config(config: CSDActConfig) -> None:
    if not config.subject_id.strip():
        raise ValueError("subject_id is required.")
    if config.select_streamlines <= 0:
        raise ValueError("select_streamlines must be > 0.")
    if config.min_length_mm <= 0 or config.max_length_mm <= config.min_length_mm:
        raise ValueError("CSD/ACT streamline lengths require 0 < min_length_mm < max_length_mm.")
    if config.random_seed is not None and config.random_seed < 0:
        raise ValueError("random_seed must be >= 0.")
    if config.seeding not in SEEDING_MODES:
        raise ValueError(f"seeding must be one of {', '.join(SEEDING_MODES)}; got {config.seeding!r}.")
    if config.nthreads is not None and config.nthreads < 0:
        raise ValueError("nthreads must be >= 0 when set.")
    if anatomy_space_matches(config) is False and not config.allow_anatomy_space_mismatch:
        raise ValueError(
            "ACT anatomy was derived from a different DWI than the CSD input "
            f"(anatomy: {config.anatomy_source_dwi}; CSD: {config.dwi_path}). Run DDSeg/DDParcel on the same "
            "(preprocessed) DWI, or explicitly allow the mismatch."
        )
    for label, path in (
        ("dwi_path", config.dwi_path),
        ("bval_path", config.bval_path),
        ("bvec_path", config.bvec_path),
        ("mask_path", config.mask_path),
        ("five_tt_path", config.five_tt_path),
        ("gmwmi_path", config.gmwmi_path),
    ):
        if not path.expanduser().is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")


def anatomy_space_matches(config: CSDActConfig) -> Optional[bool]:
    if config.anatomy_source_dwi is None:
        return None
    return Path(config.anatomy_source_dwi).expanduser().resolve() == Path(config.dwi_path).expanduser().resolve()


def effective_nthreads(config: CSDActConfig) -> Optional[int]:
    """MRtrix -nthreads: the explicit value, else the stage CPU reservation, else None (MRtrix default)."""

    if config.nthreads is not None:
        return int(config.nthreads)
    from shared.numeric_threads import reserved_stage_cpus

    return reserved_stage_cpus()


def tckgen_thread_count(config: CSDActConfig) -> Optional[int]:
    """Effective tckgen -nthreads: 0 when seeded, else the explicit value or the stage reservation (None = MRtrix default)."""

    if config.random_seed is not None:
        return 0
    return effective_nthreads(config)


def sift2_mu_path(tractogram: Path) -> Path:
    return tractogram.with_name(f"{tractogram.stem}_sift2_mu.txt")


def reproducibility_record(config: CSDActConfig) -> dict[str, object]:
    threads = tckgen_thread_count(config)
    seeded = config.random_seed is not None
    return {
        "random_seed": config.random_seed,
        "seed_mechanism": "MRTRIX_RNG_SEED environment variable" if seeded else None,
        "nthreads_requested": config.nthreads,
        "tckgen_nthreads": threads,
        "tckgen_nthreads_pinned_for_seed": seeded,
        "pretracking_nthreads": effective_nthreads(config),
        "tcksift2_nthreads": effective_nthreads(config),
        "tckgen_bit_reproducible": bool(seeded and threads == 0),
        "note": (
            "A seeded tckgen run is bit-reproducible only single-threaded (-nthreads 0); this was verified "
            "on HCP 100307 (identical streamline data, header timestamp differs). With more threads the RNG "
            "stream is consumed in a run-dependent order and repeats are only statistically equivalent."
        ),
    }


def build_csd_act_commands(config: CSDActConfig) -> tuple[tuple[str, ...], ...]:
    output_dir = config.output_dir.expanduser().resolve()
    tractogram_dir = (
        config.tractogram_dir.expanduser().resolve()
        if config.tractogram_dir is not None
        else output_dir.parent / "tractograms" / "csd_act"
    )
    dwi_mif = output_dir / f"{config.subject_id}_dwi.mif"
    mask_mif = output_dir / f"{config.subject_id}_mask.mif"
    wm_response = output_dir / f"{config.subject_id}_response_wm.txt"
    gm_response = output_dir / f"{config.subject_id}_response_gm.txt"
    csf_response = output_dir / f"{config.subject_id}_response_csf.txt"
    wm_fod = output_dir / f"{config.subject_id}_wmfod.mif"
    gm = output_dir / f"{config.subject_id}_gm.mif"
    csf = output_dir / f"{config.subject_id}_csf.mif"
    wm_fod_norm = output_dir / f"{config.subject_id}_wmfod_norm.mif"
    gm_norm = output_dir / f"{config.subject_id}_gm_norm.mif"
    csf_norm = output_dir / f"{config.subject_id}_csf_norm.mif"
    tractogram = tractogram_dir / f"{config.subject_id}_csd_act_{config.algorithm.lower()}.tck"
    weights = tractogram.with_name(f"{tractogram.stem}_sift2_weights.txt")

    commands: list[tuple[str, ...]] = [
        (
            _cmd("mrconvert", config.mrtrix_bin_dir),
            config.dwi_path.expanduser().resolve().as_posix(),
            dwi_mif.as_posix(),
            "-fslgrad",
            config.bvec_path.expanduser().resolve().as_posix(),
            config.bval_path.expanduser().resolve().as_posix(),
            "-force",
        ),
        (
            _cmd("mrconvert", config.mrtrix_bin_dir),
            config.mask_path.expanduser().resolve().as_posix(),
            mask_mif.as_posix(),
            "-force",
        ),
        (
            _cmd("dwi2response", config.mrtrix_bin_dir),
            "dhollander",
            dwi_mif.as_posix(),
            wm_response.as_posix(),
            gm_response.as_posix(),
            csf_response.as_posix(),
            "-mask",
            mask_mif.as_posix(),
            "-force",
        ),
        (
            _cmd("dwi2fod", config.mrtrix_bin_dir),
            "msmt_csd",
            dwi_mif.as_posix(),
            wm_response.as_posix(),
            wm_fod.as_posix(),
            gm_response.as_posix(),
            gm.as_posix(),
            csf_response.as_posix(),
            csf.as_posix(),
            "-mask",
            mask_mif.as_posix(),
            "-force",
        ),
        (
            _cmd("mtnormalise", config.mrtrix_bin_dir),
            wm_fod.as_posix(),
            wm_fod_norm.as_posix(),
            gm.as_posix(),
            gm_norm.as_posix(),
            csf.as_posix(),
            csf_norm.as_posix(),
            "-mask",
            mask_mif.as_posix(),
            "-force",
        ),
    ]
    if config.seeding == "dynamic":
        seed_options = ["-seed_dynamic", wm_fod_norm.as_posix()]
    else:
        seed_options = ["-seed_gmwmi", config.gmwmi_path.expanduser().resolve().as_posix()]
    tckgen = [
        _cmd("tckgen", config.mrtrix_bin_dir),
        wm_fod_norm.as_posix(),
        tractogram.as_posix(),
        "-algorithm",
        config.algorithm,
        "-act",
        config.five_tt_path.expanduser().resolve().as_posix(),
        *seed_options,
        "-backtrack",
        "-crop_at_gmwmi",
        "-select",
        str(config.select_streamlines),
        "-minlength",
        str(config.min_length_mm),
        "-maxlength",
        str(config.max_length_mm),
        "-force",
    ]
    if config.step_size_mm is not None:
        tckgen.extend(["-step", str(config.step_size_mm)])
    if config.cutoff is not None:
        tckgen.extend(["-cutoff", str(config.cutoff)])
    tckgen_threads = tckgen_thread_count(config)
    if tckgen_threads is not None:
        tckgen.extend(["-nthreads", str(tckgen_threads)])
    commands.append(tuple(tckgen))
    if config.use_sift2:
        tcksift2 = [
            _cmd("tcksift2", config.mrtrix_bin_dir),
            tractogram.as_posix(),
            wm_fod_norm.as_posix(),
            weights.as_posix(),
            "-act",
            config.five_tt_path.expanduser().resolve().as_posix(),
            "-out_mu",
            sift2_mu_path(tractogram).as_posix(),
            "-force",
        ]
        sift2_threads = effective_nthreads(config)
        if sift2_threads is None and (os.cpu_count() or 1) > 36:
            # Avoid dual-socket NUMA contention in tcksift2 on >36-CPU servers while keeping <=36 unchanged.
            sift2_threads = 36
        if sift2_threads is not None:
            tcksift2.extend(["-nthreads", str(sift2_threads)])
        commands.append(tuple(tcksift2))
    if config.export_vtk:
        commands.append(
            (
                _cmd("tckconvert", config.mrtrix_bin_dir),
                tractogram.as_posix(),
                tractogram.with_suffix(".vtk").as_posix(),
                "-force",
            )
        )
    if effective_nthreads(config) is not None:
        commands = [
            command if "-nthreads" in command else (*command, "-nthreads", str(effective_nthreads(config)))
            for command in commands
        ]
    return tuple(commands)


def _tractogram_summary(path: Path) -> dict[str, object]:
    """Decode every streamline and return the evidence used by CSD/ACT QC."""

    import nibabel as nib
    import numpy as np

    seq = nib.streamlines.load(str(path), lazy_load=False).streamlines
    if hasattr(seq, "_data") and hasattr(seq, "_offsets") and hasattr(seq, "_lengths"):
        raw_data = np.asarray(seq._data)
        lengths_arr = np.asarray(seq._lengths, dtype=np.int64)
        offsets_arr = np.asarray(seq._offsets, dtype=np.int64)
        n_sl = len(lengths_arr)
        is_contiguous = (
            n_sl == 0
            or (
                int(offsets_arr[0]) == 0
                and int(offsets_arr[-1] + lengths_arr[-1]) <= raw_data.shape[0]
                and (n_sl == 1 or bool(np.all(offsets_arr[1:] == offsets_arr[:-1] + lengths_arr[:-1])))
            )
        )
        if (
            raw_data.ndim == 2
            and raw_data.shape[1] == 3
            and len(lengths_arr) == len(offsets_arr)
            and bool(np.all(lengths_arr >= 2))
            and is_contiguous
            and n_sl > 1024
        ):
            # Stream chunks of 65,536 streamlines (~15 MiB working buffer vs ~8 GiB full float64 copy)
            # and reduce with vectorized np.add.reduceat (avoids 1M-iteration Python loop).
            values = np.empty(n_sl, dtype=np.float64)
            all_points_finite = True
            chunk_sl = 65536
            for s0 in range(0, n_sl, chunk_sl):
                s1 = min(n_sl, s0 + chunk_sl)
                o_sub = offsets_arr[s0:s1]
                l_sub = lengths_arr[s0:s1]
                p0 = int(o_sub[0])
                p1 = int(o_sub[-1] + l_sub[-1])
                pts = np.asarray(raw_data[p0:p1], dtype=np.float64)
                if not bool(np.isfinite(pts).all()):
                    all_points_finite = False
                    break
                diffs = pts[1:] - pts[:-1]
                seg_norms = np.sqrt(np.einsum("ij,ij->i", diffs, diffs))
                rel_o = o_sub - p0
                if s1 - s0 > 1:
                    seg_norms[rel_o[:-1] + l_sub[:-1] - 1] = 0.0
                values[s0:s1] = np.add.reduceat(seg_norms, rel_o)
            if not all_points_finite:
                lengths: list[float] = []
                for streamline in seq:
                    points = np.asarray(streamline, dtype=np.float64)
                    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
                        all_points_finite = False
                        continue
                    if not np.isfinite(points).all():
                        all_points_finite = False
                        continue
                    lengths.append(float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()))
                values = np.asarray(lengths, dtype=np.float64)
        elif (
            raw_data.ndim == 2
            and raw_data.shape[1] == 3
            and len(lengths_arr) == len(offsets_arr)
            and bool(np.all(lengths_arr >= 2))
            and bool(np.isfinite(raw_data).all())
        ):
            all_points_finite = True
            if n_sl:
                data = np.asarray(raw_data, dtype=np.float64)
                diffs = data[1:] - data[:-1]
                seg_norms = np.linalg.norm(diffs, axis=1)
                values = np.array(
                    [
                        float(seg_norms[offset : offset + length - 1].sum())
                        for offset, length in zip(offsets_arr.tolist(), lengths_arr.tolist())
                    ],
                    dtype=np.float64,
                )
            else:
                values = np.empty(0, dtype=np.float64)
        else:
            lengths: list[float] = []
            all_points_finite = True
            for streamline in seq:
                points = np.asarray(streamline, dtype=np.float64)
                if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
                    all_points_finite = False
                    continue
                if not np.isfinite(points).all():
                    all_points_finite = False
                    continue
                lengths.append(float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()))
            values = np.asarray(lengths, dtype=np.float64)
    else:
        lengths = []
        all_points_finite = True
        for streamline in seq:
            points = np.asarray(streamline, dtype=np.float64)
            if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
                all_points_finite = False
                continue
            if not np.isfinite(points).all():
                all_points_finite = False
                continue
            lengths.append(float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()))
        values = np.asarray(lengths, dtype=np.float64)
    summary: dict[str, object] = {
        "file": _file_info(path),
        "streamline_count": int(values.size),
        "all_points_finite": bool(all_points_finite),
    }
    if values.size:
        summary["fraction_shorter_than_20mm"] = float(np.mean(values < 20.0))
        summary["length_mm"] = {
            "min": float(np.min(values)),
            "p05": float(np.percentile(values, 5)),
            "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }
    return summary


def _sift2_summary(path: Path, expected_count: int) -> dict[str, object]:
    import numpy as np

    raw_bytes = path.read_bytes()
    data_lines = [ln for ln in raw_bytes.splitlines() if ln and not ln.lstrip().startswith(b"#")]
    if data_lines:
        values = np.fromstring(b" ".join(data_lines).decode("ascii", errors="replace"), dtype=np.float64, sep=" ")
    else:
        values = np.empty(0, dtype=np.float64)
    return {
        "file": _file_info(path),
        "weight_count": int(values.size),
        "expected_count": int(expected_count),
        "all_finite": bool(np.isfinite(values).all()),
        "all_nonnegative": bool(np.all(values >= 0.0)),
        "positive_count": int(np.count_nonzero(values > 0.0)),
        "sum": float(np.sum(values)) if values.size else 0.0,
    }


def _sift2_mu_summary(path: Path) -> dict[str, object]:
    import numpy as np

    values = np.asarray(np.loadtxt(path, ndmin=1), dtype=np.float64).reshape(-1)
    value = float(values[0]) if values.size == 1 else None
    return {
        "file": _file_info(path),
        "value": value,
        "valid": bool(value is not None and np.isfinite(value) and value > 0.0),
    }


def _vtk_streamline_summary(path: Path) -> dict[str, object]:
    import re

    pattern = re.compile(rb"(?im)^[ \t]*LINES[ \t]+(\d+)[ \t]+")
    chunk_size = 8 * 1024 * 1024
    overlap = 64
    tail = b""
    match = None
    with path.open("rb") as stream:
        while True:
            buf = stream.read(chunk_size)
            if not buf:
                break
            window = tail + buf
            search_pos = 0
            while True:
                idx_upper = window.find(b"LINES", search_pos)
                idx_lower = window.find(b"lines", search_pos)
                if idx_upper == -1 and idx_lower == -1:
                    break
                pos = idx_upper if idx_lower == -1 else (idx_lower if idx_upper == -1 else min(idx_upper, idx_lower))
                line_start = window.rfind(b"\n", 0, pos)
                line_start = 0 if line_start == -1 else line_start + 1
                m = pattern.match(window, line_start)
                if m is not None:
                    match = m
                    break
                search_pos = pos + 5
            if match is not None:
                break
            tail = window[-overlap:]
    if match is None:
        # Rare mixed-case fallback (e.g., "Lines") without penalizing the common uppercase/lowercase path.
        with path.open("rb") as stream:
            for line in stream:
                match = re.match(rb"(?i)^\s*LINES\s+(\d+)\s+", line)
                if match is not None:
                    break
    if match is None:
        raise ValueError("VTK LINES count was not found")
    return {
        "file": _file_info(path),
        "streamline_count": int(match.group(1)),
    }


def _validate_generated_outputs(
    config: CSDActConfig,
    tractogram: Path,
    tractogram_trk: Optional[Path],
    tractogram_vtk: Optional[Path],
    weights: Optional[Path],
) -> tuple[dict[str, object], Optional[str]]:
    """Validate generated tractography before a run can report completion."""

    try:
        tck_summary = _tractogram_summary(tractogram)
        summaries: dict[str, object] = {"tck": tck_summary}
        expected_count = int(config.select_streamlines)
        count = int(tck_summary["streamline_count"])
        length_summary = dict(tck_summary.get("length_mm") or {})
        valid = (
            bool(tck_summary["all_points_finite"])
            and count == expected_count
            and bool(length_summary)
            and float(length_summary["min"]) + 1e-3 >= float(config.min_length_mm)
            and float(length_summary["max"]) - 1e-3 <= float(config.max_length_mm)
        )
        if tractogram_trk is not None:
            trk_summary = _tractogram_summary(tractogram_trk)
            summaries["trk"] = trk_summary
            valid = valid and int(trk_summary["streamline_count"]) == count and bool(
                trk_summary["all_points_finite"]
            )
        if tractogram_vtk is not None:
            vtk_summary = _vtk_streamline_summary(tractogram_vtk)
            summaries["vtk"] = vtk_summary
            valid = valid and int(vtk_summary["streamline_count"]) == count
        if weights is not None:
            weight_summary = _sift2_summary(weights, count)
            summaries["sift2"] = weight_summary
            mu_summary = _sift2_mu_summary(sift2_mu_path(tractogram))
            summaries["sift2_mu"] = mu_summary
            valid = valid and (
                int(weight_summary["weight_count"]) == count
                and bool(weight_summary["all_finite"])
                and bool(weight_summary["all_nonnegative"])
                and int(weight_summary["positive_count"]) > 0
                and bool(mu_summary["valid"])
            )
        if not valid:
            return summaries, "Generated CSD/ACT tractography failed its scientific output contract."
        return summaries, None
    except Exception as exc:
        return {}, f"Unable to validate generated CSD/ACT outputs: {type(exc).__name__}: {exc}"


def export_tck_to_trk(tck_path: Path, reference_image_path: Path, trk_path: Path) -> Path:
    """Export an MRtrix TCK tractogram as TRK for TractQuerier/WMQL users.

    MRtrix is the preferred backend for ACT, but TractQuerier reads TRK in the
    current Python environment. Keeping this conversion inside the CSD/ACT
    backend avoids hidden one-off shell steps between ACT and WMQL.
    """

    try:
        import nibabel as nib
        from nibabel.streamlines import Field
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("TCK to TRK export requires nibabel.") from exc

    tck = tck_path.expanduser().resolve()
    reference = reference_image_path.expanduser().resolve()
    trk = trk_path.expanduser().resolve()
    if not tck.is_file():
        raise FileNotFoundError(f"TCK tractogram does not exist: {tck}")
    if not reference.is_file():
        raise FileNotFoundError(f"Reference image does not exist: {reference}")
    trk.parent.mkdir(parents=True, exist_ok=True)

    reference_image = nib.load(reference.as_posix())
    tractogram = nib.streamlines.load(tck.as_posix()).tractogram
    header = nib.streamlines.trk.TrkFile.create_empty_header()
    header[Field.VOXEL_TO_RASMM] = reference_image.affine
    header[Field.VOXEL_SIZES] = reference_image.header.get_zooms()[:3]
    header[Field.DIMENSIONS] = reference_image.shape[:3]
    header[Field.VOXEL_ORDER] = "RAS"
    nib.streamlines.save(nib.streamlines.TrkFile(tractogram, header), trk.as_posix())
    return trk


def _fod_preparation_paths(subject_id: str, output_dir: Path) -> dict[str, Path]:
    return {
        "dwi_mif": output_dir / f"{subject_id}_dwi.mif",
        "mask_mif": output_dir / f"{subject_id}_mask.mif",
        "wm_response": output_dir / f"{subject_id}_response_wm.txt",
        "gm_response": output_dir / f"{subject_id}_response_gm.txt",
        "csf_response": output_dir / f"{subject_id}_response_csf.txt",
        "wm_fod": output_dir / f"{subject_id}_wmfod.mif",
        "gm": output_dir / f"{subject_id}_gm.mif",
        "csf": output_dir / f"{subject_id}_csf.mif",
        "wm_fod_norm": output_dir / f"{subject_id}_wmfod_norm.mif",
        "gm_norm": output_dir / f"{subject_id}_gm_norm.mif",
        "csf_norm": output_dir / f"{subject_id}_csf_norm.mif",
    }


def _fod_preparation_receipt_path(output_dir: Path) -> Path:
    return output_dir / "csd_fod_preparation.json"


def _fod_preparation_inputs(config: CSDActConfig) -> dict[str, object]:
    return {
        "subject_id": config.subject_id,
        "dwi": _file_info(config.dwi_path),
        "bval": _file_info(config.bval_path),
        "bvec": _file_info(config.bvec_path),
        "mask": _file_info(config.mask_path),
        "random_seed": config.random_seed,
        "pretracking_nthreads": effective_nthreads(config),
    }


def _fod_inputs_match(recorded: object, expected: object) -> bool:
    from shared.cache_reuse import file_records_equivalent

    if not isinstance(recorded, dict) or not isinstance(expected, dict):
        return False
    if (recorded.get("subject_id") != expected.get("subject_id")
            or recorded.get("random_seed") != expected.get("random_seed")):
        return False
    return all(
        file_records_equivalent(recorded.get(key), expected.get(key), allow_relocated=True)
        for key in ("dwi", "bval", "bvec", "mask")
    )


def _prepared_fod_reusable(config: CSDActConfig, output_dir: Path) -> bool:
    from shared.cache_reuse import file_record_matches

    if not config.reuse_prepared_fod:
        return False
    receipt_path = _fod_preparation_receipt_path(output_dir)
    if not receipt_path.is_file():
        return False
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if receipt.get("kind") != "mrtrix_csd_fod_preparation" or receipt.get("version") != 1:
        return False
    if not _fod_inputs_match(receipt.get("inputs"), _fod_preparation_inputs(config)):
        return False
    paths = _fod_preparation_paths(config.subject_id, output_dir)
    recorded_artifacts = receipt.get("artifacts")
    if not isinstance(recorded_artifacts, dict):
        return False
    for key, path in paths.items():
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        if not file_record_matches(recorded_artifacts.get(key), path, allow_relocated=True):
            return False
    return True


def _write_fod_preparation_receipt(config: CSDActConfig, output_dir: Path) -> bool:
    paths = _fod_preparation_paths(config.subject_id, output_dir)
    if not all(path.is_file() and path.stat().st_size > 0 for path in paths.values()):
        return False
    receipt = {
        "kind": "mrtrix_csd_fod_preparation",
        "version": 1,
        "inputs": _fod_preparation_inputs(config),
        "artifacts": {key: _file_info(path) for key, path in paths.items()},
    }
    receipt_path = _fod_preparation_receipt_path(output_dir)
    temporary = receipt_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(receipt_path)
    return True


def _optimize_dwi_mif_volume_strides_in_ram(dwi_mif: Path) -> None:
    """Transpose 4-D ``.mif`` to volume-innermost strides via bounded slab I/O on macOS.

    MRtrix3 memory-maps uncompressed ``.mif`` files on local APFS. When ``mrconvert
    -strides 0,0,0,1`` or ``dwi2response`` transposes a multi-gigabyte 4-D ``.mif``
    from NIfTI volume-outermost layout (``layout: ...,+3``) to volume-innermost
    layout (``layout: ...,+0``) via ``mmap(MAP_SHARED)``, macOS's ~4 GiB file-backed
    page-cache limit causes >1 TB of page-fault writebacks (>30 min on HCP 100307).
    Streaming spatial slabs in bounded anonymous RAM (~350 MiB peak) completes in
    ~10-20 seconds with bit-identical voxel values even on 8-16 GiB Macs.
    """

    if sys.platform != "darwin" or not dwi_mif.is_file():
        return
    tmp_mif = dwi_mif.with_suffix(".mif.tmp")
    try:
        import shutil
        import numpy as np

        with dwi_mif.open("rb") as handle:
            head_chunk = handle.read(65536)
        end_marker = b"\nEND\n"
        if end_marker not in head_chunk:
            return
        hdr_end = head_chunk.index(end_marker) + len(end_marker)
        header = head_chunk[:hdr_end].decode("utf-8", errors="replace")
        dims: Optional[tuple[int, ...]] = None
        layout_tokens: Optional[list[str]] = None
        layout_line_old: Optional[str] = None
        datatype: Optional[str] = None
        offset: Optional[int] = None
        for line in header.splitlines():
            if line.startswith("dim:"):
                dims = tuple(int(x.strip()) for x in line.split(":", 1)[1].split(","))
            elif line.startswith("layout:"):
                layout_line_old = line
                layout_tokens = [x.strip() for x in line.split(":", 1)[1].split(",")]
            elif line.startswith("datatype:"):
                datatype = line.split(":", 1)[1].strip()
            elif line.startswith("file:"):
                parts = line.split()
                if len(parts) >= 2 and parts[-2] == ".":
                    offset = int(parts[-1])
        if (
            dims is None
            or len(dims) != 4
            or layout_tokens is None
            or len(layout_tokens) != 4
            or layout_line_old is None
            or datatype != "Float32LE"
            or offset is None
        ):
            return
        ranks = [int(tok.lstrip("+-")) for tok in layout_tokens]
        signs = ["-" if tok.startswith("-") else "+" for tok in layout_tokens]
        if ranks[3] != 3 or sorted(ranks[:3]) != [0, 1, 2]:
            return
        spatial_by_rank = {ranks[axis]: dims[axis] for axis in range(3)}
        d_vols = int(dims[3])
        s2, s1, s0 = int(spatial_by_rank[2]), int(spatial_by_rank[1]), int(spatial_by_rank[0])
        if d_vols <= 0 or s2 <= 0 or s1 <= 0 or s0 <= 0:
            return
        expected_bytes = offset + d_vols * s2 * s1 * s0 * 4
        file_size = dwi_mif.stat().st_size
        if file_size < expected_bytes:
            return
        new_tokens = [f"{signs[i]}{ranks[i] + 1}" for i in range(3)] + [f"{signs[3]}0"]
        layout_line_new = f"layout: {','.join(new_tokens)}"
        if len(layout_line_new) != len(layout_line_old):
            return
        new_header = header.replace(layout_line_old + "\n", layout_line_new + "\n", 1)
        new_header_bytes = new_header.encode("utf-8")
        if len(new_header_bytes) != hdr_end:
            return
        try:
            if shutil.disk_usage(dwi_mif.parent).free < expected_bytes + 64 * 1024 * 1024:
                return
        except OSError:
            pass

        # Target <=192 MiB input slab buffer (+ <=192 MiB transposed output slab = <400 MiB peak RAM),
        # and skip cleanly if available RAM cannot hold even a single input+output spatial slab.
        slice_bytes = s1 * s0 * 4
        vol_bytes = s2 * slice_bytes
        bytes_per_s2_across_vols = max(1, d_vols * slice_bytes)
        try:
            from shared.hardware_adapt import query_host_available_ram_bytes

            avail_ram = int(query_host_available_ram_bytes())
        except Exception:
            avail_ram = 0
        min_slab_ram = max(2 * bytes_per_s2_across_vols, 64 * 1024 * 1024)
        if avail_ram > 0 and avail_ram < min_slab_ram:
            return
        slab_budget = (
            min(192 * 1024 * 1024, max(bytes_per_s2_across_vols, avail_ram // 8))
            if avail_ram > 0
            else 192 * 1024 * 1024
        )
        slab_s2 = max(1, min(s2, slab_budget // bytes_per_s2_across_vols))

        with dwi_mif.open("rb") as in_f, tmp_mif.open("wb") as out_f:
            out_f.write(new_header_bytes)
            if offset > hdr_end:
                in_f.seek(hdr_end)
                out_f.write(in_f.read(offset - hdr_end))
            buf_full = np.empty((d_vols, slab_s2, s1, s0), dtype="<f4")
            for s2_start in range(0, s2, slab_s2):
                s2_len = min(slab_s2, s2 - s2_start)
                buf = buf_full if s2_len == slab_s2 else np.empty((d_vols, s2_len, s1, s0), dtype="<f4")
                slab_bytes = s2_len * slice_bytes
                for vol_idx in range(d_vols):
                    in_f.seek(offset + vol_idx * vol_bytes + s2_start * slice_bytes)
                    dest = memoryview(buf[vol_idx].reshape(-1)).cast("B")
                    read_total = 0
                    while read_total < slab_bytes:
                        chunk_n = in_f.readinto(dest[read_total:])
                        if not chunk_n:
                            raise EOFError("Unexpected EOF while transposing 4D .mif slab")
                        read_total += chunk_n
                slab_out = np.ascontiguousarray(np.moveaxis(buf, 0, -1))
                out_f.write(memoryview(slab_out.reshape(-1)).cast("B"))
            if file_size > expected_bytes:
                in_f.seek(expected_bytes)
                shutil.copyfileobj(in_f, out_f, length=8 * 1024 * 1024)
        tmp_mif.replace(dwi_mif)
    except Exception:
        try:
            tmp_mif.unlink(missing_ok=True)
        except OSError:
            pass
        return


@scheduled_stage('csd_act')
def run_csd_act(config: CSDActConfig, *, log: Optional[Callable[[str], None]] = None) -> CSDActResult:
    _validate_config(config)
    output_dir = config.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tractogram_dir = (
        config.tractogram_dir.expanduser().resolve()
        if config.tractogram_dir is not None
        else output_dir.parent / "tractograms" / "csd_act"
    )
    tractogram_dir.mkdir(parents=True, exist_ok=True)

    wm_fod = output_dir / f"{config.subject_id}_wmfod.mif"
    wm_fod_norm = output_dir / f"{config.subject_id}_wmfod_norm.mif"
    tractogram = tractogram_dir / f"{config.subject_id}_csd_act_{config.algorithm.lower()}.tck"
    weights = tractogram.with_name(f"{tractogram.stem}_sift2_weights.txt") if config.use_sift2 else None
    manifest_path = output_dir / "csd_act_manifest.json"
    qc_path = output_dir / "csd_act_qc.json"
    tractogram_trk = tractogram.with_suffix(".trk") if config.export_trk else None
    tractogram_vtk = tractogram.with_suffix(".vtk") if config.export_vtk else None
    backend_status = inspect_mrtrix_csd_backend(
        config.mrtrix_bin_dir,
        require_tckconvert=config.export_vtk,
    )
    commands = build_csd_act_commands(config)

    manifest: dict[str, object] = {
        "kind": "mrtrix_csd_act",
        "version": CSD_ACT_MANIFEST_VERSION,
        "subject_id": config.subject_id,
        "executed": bool(config.execute),
        "working_directory": output_dir.as_posix(),
        "status": "running" if config.execute else "planned",
        "backend": backend_status,
        "parameters": {
            "algorithm": config.algorithm,
            "select_streamlines": config.select_streamlines,
            "min_length_mm": config.min_length_mm,
            "max_length_mm": config.max_length_mm,
            "step_size_mm": config.step_size_mm,
            "cutoff": config.cutoff,
            "random_seed": config.random_seed,
            "seeding": config.seeding,
            "seed_image": (
                wm_fod_norm.as_posix()
                if config.seeding == "dynamic"
                else config.gmwmi_path.expanduser().resolve().as_posix()
            ),
            "nthreads": config.nthreads,
            "tckgen_nthreads": tckgen_thread_count(config),
            "use_sift2": config.use_sift2,
            "export_trk": config.export_trk,
            "export_vtk": config.export_vtk,
            "tractogram_dir": tractogram_dir.as_posix(),
            "mrtrix_bin_dir": config.mrtrix_bin_dir.expanduser().resolve().as_posix()
            if config.mrtrix_bin_dir is not None
            else None,
        },
        "dependencies": {
            "dwi": _file_info(config.dwi_path),
            "bval": _file_info(config.bval_path),
            "bvec": _file_info(config.bvec_path),
            "mask": _file_info(config.mask_path),
            "five_tt": _file_info(config.five_tt_path),
            "gmwmi": _file_info(config.gmwmi_path),
        },
        "outputs": {
            "wm_fod": wm_fod.as_posix(),
            "wm_fod_norm": wm_fod_norm.as_posix(),
            "tractogram": tractogram.as_posix(),
            "tractogram_trk": tractogram_trk.as_posix() if tractogram_trk else None,
            "tractogram_vtk": tractogram_vtk.as_posix() if tractogram_vtk else None,
            "sift2_weights": weights.as_posix() if weights else None,
            "sift2_mu": sift2_mu_path(tractogram).as_posix() if weights else None,
            "qc": qc_path.as_posix(),
        },
        "commands": [list(command) for command in commands],
        "anatomy_space": {
            "anatomy_source_dwi": Path(config.anatomy_source_dwi).expanduser().resolve().as_posix()
            if config.anatomy_source_dwi is not None
            else None,
            "csd_dwi": Path(config.dwi_path).expanduser().resolve().as_posix(),
            "same_dwi": anatomy_space_matches(config),
            "mismatch_allowed": bool(config.allow_anatomy_space_mismatch),
        },
        "reproducibility": reproducibility_record(config),
        "reproducibility_note": reproducibility_record(config)["note"],
    }
    qc: dict[str, object] = {
        "kind": "mrtrix_csd_act_qc",
        "version": CSD_ACT_MANIFEST_VERSION,
        "subject_id": config.subject_id,
        "status": "planned",
        "executed": False,
        "backend_available": bool(backend_status["available"]),
        "missing_commands": backend_status["missing_commands"],
        "wm_fod_exists": wm_fod.is_file(),
        "wm_fod_norm_exists": wm_fod_norm.is_file(),
        "tractogram_exists": tractogram.is_file(),
        "tractogram_trk_exists": tractogram_trk.is_file() if tractogram_trk else None,
        "tractogram_vtk_exists": tractogram_vtk.is_file() if tractogram_vtk else None,
        "sift2_weights_exists": weights.is_file() if weights else None,
        "return_code": None,
        "elapsed_seconds": 0.0,
        "error": None,
        "scientific_output_summary": {},
    }
    if config.act_prep_qc_path is not None:
        preparation = json.loads(config.act_prep_qc_path.read_text(encoding="utf-8"))
        if preparation.get("status") != "completed":
            raise ValueError("CSD/ACT requires completed ACT preparation QC.")
        prior_record = {"qc_path": str(config.act_prep_qc_path.resolve()),
            **{key: preparation.get(key) for key in (
                "anatomical_prior_status", "sgm_from_ddparcel", "pathology_channel", "warnings", "anatomical_review")}}
        manifest["act_preparation"] = prior_record
        qc["act_preparation"] = prior_record
        manifest["dependencies"]["act_prep_qc"] = _file_info(config.act_prep_qc_path)

    return_code: Optional[int] = None
    error: Optional[str] = None
    phase_timings: list[dict[str, object]] = []
    manifest['phase_timings'] = phase_timings
    qc['phase_timings'] = phase_timings
    timing_lock = Lock()
    def persist_timings():
        with timing_lock:
            temporary = manifest_path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            temporary.replace(manifest_path)

    start = time.monotonic()
    if config.execute:
        if not backend_status["available"]:
            missing = ", ".join(str(item) for item in backend_status["missing_commands"])
            raise RuntimeError(f"MRtrix3 CSD/ACT backend is incomplete. Missing command(s): {missing}")
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # MRtrix3 ignores "-config RandomSeed <n>" on the command line; the
        # seed must be provided via the MRTRIX_RNG_SEED environment variable.
        effective_mrtrix_bin = config.mrtrix_bin_dir
        if effective_mrtrix_bin is None and commands and Path(commands[0][0]).is_file():
            effective_mrtrix_bin = Path(commands[0][0]).resolve().parent
        command_env = managed_tool_environment(
            extra_env={"MRTRIX_RNG_SEED": str(config.random_seed)} if config.random_seed is not None else None,
            mrtrix_bin_dir=effective_mrtrix_bin,
        )
        dwi_mif = output_dir / f"{config.subject_id}_dwi.mif"
        disable_csd_accel = os.environ.get("SLICERDSPACE_DISABLE_CSD_ACCEL", "").strip().lower() in {"1", "true", "yes"}
        try:
            fod_reused = _prepared_fod_reusable(config, output_dir)
            manifest["fod_preparation_reused"] = fod_reused
            qc["fod_preparation_reused"] = fod_reused
            active_commands = list(commands[5:] if fod_reused else commands)
            if fod_reused:
                _emit(f"[Tractography] Reusing verified CSD/FOD preparation in {output_dir}", log)

            # Split post-tckgen independent consumers (tcksift2, tckconvert, export_tck_to_trk)
            # so they run concurrently once tractogram.tck is finalized.
            tckgen_pos = next(
                (i for i, cmd in enumerate(active_commands) if Path(cmd[0]).stem.lower() == "tckgen"),
                len(active_commands) - 1,
            )
            serial_commands = active_commands if disable_csd_accel else active_commands[: tckgen_pos + 1]
            parallel_mrtrix_commands = [] if disable_csd_accel else active_commands[tckgen_pos + 1 :]

            for idx, command in enumerate(serial_commands):
                exec_cmd = command
                is_dwi_mrconvert = (
                    Path(command[0]).stem.lower() == "mrconvert"
                    and len(command) > 2
                    and Path(command[2]) == dwi_mif
                )
                if not disable_csd_accel and is_dwi_mrconvert:
                    # Reuse an already-cached uncompressed .nii if a prior stage produced one (read-only lookup).
                    try:
                        from shared.diffusion_io import get_cached_uncompressed_nifti

                        cached_dwi = get_cached_uncompressed_nifti(config.dwi_path)
                        if cached_dwi is not None and cached_dwi.is_file():
                            exec_cmd = (exec_cmd[0], cached_dwi.as_posix(), *exec_cmd[2:])
                    except Exception:
                        pass
                    if sys.platform != "darwin" and "-strides" not in exec_cmd:
                        exec_cmd = (*exec_cmd, "-strides", "0,0,0,1")
                argv, env = _mrtrix_csd_invocation(exec_cmd, command_env)
                _emit(f"[Tractography] Running MRtrix CSD/ACT command: {' '.join(argv)}", log)
                with _timed_step(phase_timings, Path(command[0]).name, persist_timings, argv) as phase:
                    completed = subprocess.run(argv, check=True, env=env, cwd=output_dir, **subprocess_no_window_kwargs())
                    return_code = completed.returncode
                    phase['return_code'] = return_code
                    if Path(command[0]).name == "mrconvert" and len(command) > 2 and Path(command[2]) == dwi_mif:
                        _optimize_dwi_mif_volume_strides_in_ram(dwi_mif)
                if not fod_reused and idx == 4:
                    _write_fod_preparation_receipt(config, output_dir)

            if not config.use_sift2:
                # Never leave stale SIFT2 weights from an earlier SIFT2-enabled run beside a fresh tractogram.
                tractogram.with_name(f"{tractogram.stem}_sift2_weights.txt").unlink(missing_ok=True)
                sift2_mu_path(tractogram).unlink(missing_ok=True)

            if not disable_csd_accel and (parallel_mrtrix_commands or (config.export_trk and tractogram_trk is not None)):
                def _run_parallel_mrtrix(cmd_tuple: tuple[str, ...]) -> int:
                    p_argv, p_env = _mrtrix_csd_invocation(cmd_tuple, command_env)
                    _emit(f"[Tractography] Running MRtrix CSD/ACT command: {' '.join(p_argv)}", log)
                    with _timed_step(phase_timings, Path(cmd_tuple[0]).name, persist_timings, p_argv) as p_phase:
                        p_done = subprocess.run(p_argv, check=True, env=p_env, cwd=output_dir, **subprocess_no_window_kwargs())
                        p_phase['return_code'] = p_done.returncode
                        return p_done.returncode

                def _run_parallel_trk() -> int:
                    _emit(f"[Tractography] Exporting ACT TCK to TRK for WMQL: {tractogram_trk}", log)
                    with _timed_step(phase_timings, 'export_tck_to_trk', persist_timings):
                        export_tck_to_trk(tractogram, config.dwi_path, tractogram_trk)
                    return 0

                from shared.hardware_adapt import GIB, host_total_ram_gib, query_host_available_ram_bytes

                n_jobs = len(parallel_mrtrix_commands) + (1 if (config.export_trk and tractogram_trk is not None) else 0)
                total_ram_gib = host_total_ram_gib()
                avail_ram_b = query_host_available_ram_bytes()
                # Measured 1M-streamline peak RSS: tcksift2 ~2.4 GiB, export_tck_to_trk ~2.7 GiB,
                # tckconvert ~34 MiB. Running 2 workers on 16 GiB hosts hides tckconvert + TRK export
                # behind tcksift2 (~5.1 GiB peak combined; macOS reports ~4-5 GiB available due to
                # purgeable file cache) while keeping <=12 GiB or <3 GiB-avail hosts strictly serial.
                very_tight_ram = (total_ram_gib is not None and total_ram_gib <= 12.0) or (
                    avail_ram_b > 0 and avail_ram_b < 3 * GIB
                )
                moderate_ram = (total_ram_gib is not None and total_ram_gib <= 20.0) or (
                    avail_ram_b > 0 and avail_ram_b < 10 * GIB
                )
                if very_tight_ram:
                    post_workers = 1
                elif moderate_ram:
                    post_workers = min(2, max(1, n_jobs))
                else:
                    post_workers = max(1, n_jobs)
                with ThreadPoolExecutor(max_workers=post_workers) as post_pool:
                    post_futs = [post_pool.submit(_run_parallel_mrtrix, cmd_t) for cmd_t in parallel_mrtrix_commands]
                    if config.export_trk and tractogram_trk is not None:
                        post_futs.append(post_pool.submit(_run_parallel_trk))
                    for fut in post_futs:
                        rc = fut.result()
                        if return_code is None or rc != 0:
                            return_code = rc
            elif config.export_trk and tractogram_trk is not None:
                _emit(f"[Tractography] Exporting ACT TCK to TRK for WMQL: {tractogram_trk}", log)
                with _timed_step(phase_timings, 'export_tck_to_trk', persist_timings):
                    export_tck_to_trk(tractogram, config.dwi_path, tractogram_trk)
            with _timed_step(phase_timings, 'scientific_output_validation', persist_timings) as phase:
                scientific_summary, validation_error = _validate_generated_outputs(
                    config, tractogram, tractogram_trk, tractogram_vtk, weights,
                )
                qc["scientific_output_summary"] = scientific_summary
                if validation_error is not None:
                    error = validation_error
                    phase.update(status='failed', error=validation_error)
        except subprocess.CalledProcessError as exc:
            return_code = exc.returncode
            error = str(exc)
        except Exception as exc:
            return_code = 1
            error = str(exc)
        qc.update(
            {
                "status": "failed" if error else "completed",
                "executed": True,
                "return_code": return_code,
                "elapsed_seconds": time.monotonic() - start,
                "wm_fod_exists": wm_fod.is_file(),
                "wm_fod_norm_exists": wm_fod_norm.is_file(),
                "tractogram_exists": tractogram.is_file(),
                "tractogram_trk_exists": tractogram_trk.is_file() if tractogram_trk else None,
                "tractogram_vtk_exists": tractogram_vtk.is_file() if tractogram_vtk else None,
                "sift2_weights_exists": weights.is_file() if weights else None,
                "error": error,
            }
        )
        manifest["status"] = qc["status"]
        manifest["return_code"] = return_code
        manifest['runtime_seconds'] = qc['elapsed_seconds']
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    qc_path.write_text(json.dumps(qc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if error is not None:
        raise RuntimeError(f"MRtrix CSD/ACT execution failed: {error}")

    return CSDActResult(
        subject_id=config.subject_id,
        output_dir=output_dir,
        wm_fod_path=wm_fod,
        wm_fod_norm_path=wm_fod_norm,
        tractogram_path=tractogram,
        tractogram_trk_path=tractogram_trk,
        tractogram_vtk_path=tractogram_vtk,
        sift2_weights_path=weights,
        manifest_path=manifest_path,
        qc_path=qc_path,
        commands=commands,
        backend_status=backend_status,
        executed=bool(config.execute),
        return_code=return_code,
    )
