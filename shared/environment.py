"""Environment doctor and install-plan helpers for SlicerDSpace."""

from __future__ import annotations

import contextvars
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Optional

from shared.external_process import (
    interpreter_path,
    python_tool_environment,
    subprocess_no_window_kwargs,
    text_subprocess_kwargs,
)
from shared.model_assets import model_asset_candidates, model_asset_path_or_none


# Dependency probes launch a short-lived Python subprocess (e.g. to check
# whether a package imports, or whether CUDA is available) and must never
# block the caller indefinitely: environment discovery can run on Slicer's
# main thread, and a hung probe (e.g. a broken CUDA driver making `import
# torch` never return) would freeze the whole application. Allow enough headroom
# for cold-start dynamic-library verification on macOS/Windows (first import of torch).
DEPENDENCY_PROBE_TIMEOUT_SECONDS = 90
# D4: one worker that imports torch and exchanges an array with NumPy; a probe, so it keeps a timeout.
TORCH_ABI_PROBE_TIMEOUT_SECONDS = 120
_TORCH_ABI_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
WINDOWS_GPU_NOTE = (
    "On Windows, GPU use needs the CUDA build of torch that the Slicer PyTorch extension installs; "
    "the bundled torch runs on CPU."
)
_ACTIVE_CUDA_PROBE_CACHE: contextvars.ContextVar[Optional[dict[Any, Any]]] = contextvars.ContextVar(
    "_ACTIVE_CUDA_PROBE_CACHE",
    default=None,
)
_ACTIVE_PYTHON_PROBE_CACHE: contextvars.ContextVar[Optional[dict[tuple[Any, ...], dict[str, Any]]]] = contextvars.ContextVar(
    "_ACTIVE_PYTHON_PROBE_CACHE",
    default=None,
)


def _probe_timeout_error(exc: subprocess.TimeoutExpired) -> str:
    return f"Dependency probe timed out after {exc.timeout:g}s"


@dataclass(frozen=True)
class DependencySpec:
    """One Python package, external command, environment variable, or resource."""

    key: str
    kind: str
    label: str
    required: bool
    targets: tuple[str, ...]
    python_import: Optional[str] = None
    python_package: Optional[str] = None
    python_install_requirement: Optional[str] = None
    python_executable: Optional[Path] = None
    python_path_entries: tuple[Path, ...] = ()
    device: Optional[str] = None
    command: Optional[str] = None
    bin_dir: Optional[Path] = None
    env_vars: tuple[str, ...] = ()
    path: Optional[Path] = None
    path_kind: str = "file"
    discovery_source: str = ""
    common_paths: tuple[Path, ...] = ()
    install_group: str = "python"
    notes: str = ""


@dataclass(frozen=True)
class DependencyStatus:
    key: str
    kind: str
    label: str
    status: str
    required: bool
    targets: tuple[str, ...]
    details: dict[str, Any] = field(default_factory=dict)
    install_hint: str = ""
    install_group: str = ""


@dataclass(frozen=True)
class TargetEnvironmentStatus:
    target: str
    status: str
    missing_required: tuple[str, ...] = ()
    missing_optional: tuple[str, ...] = ()


@dataclass(frozen=True)
class EnvironmentDoctorConfig:
    """Options needed to evaluate selected products and backend choices."""

    targets: tuple[str, ...]
    repo_root: Path
    output_dir: Optional[Path] = None
    python_executable: Optional[Path] = None
    python_path_entries: tuple[Path, ...] = ()
    loaded_slicer_modules: Optional[tuple[str, ...]] = None
    check_slicer_cli_modules: bool = False
    python_environment: Optional[str] = None
    conda_executable: Optional[Path] = None
    platform_name: Optional[str] = None
    brain_mask_backend: str = "pnl_cnn"
    brain_mask_device: str = "auto"
    brain_mask_required: bool = False
    pnl_mask_python: Optional[Path] = None
    pnl_mask_script: Optional[Path] = None
    pnl_mask_model_dir: Optional[Path] = None
    pnl_mask_ants_bin_dir: Optional[Path] = None
    pnl_mask_route: str = "auto"
    tractography_backend: str = "csd_act"
    ukf_executable: Optional[Path] = None
    connectome_backend: str = "auto"
    ddseg_device: str = "auto"
    surface_device: str = "auto"
    tractcloud_device: str = "auto"
    run_free_water: bool = False
    run_noddi: bool = False
    run_dki: bool = False
    dki_fit_method: str = "MKCURVE"
    dki_matlab_executable: Optional[Path] = None
    dki_mkcurve_root: Optional[Path] = None
    mrtrix_bin_dir: Optional[Path] = None
    preprocessing_mrtrix_bin_dir: Optional[Path] = None
    preprocessing_fsl_bin_dir: Optional[Path] = None
    preprocessing_execution_backend: Optional[str] = None
    preprocessing_reverse_phase: bool = False
    preprocessing_stages: Optional[str] = None
    postprocess_freesurfer_home: Optional[Path] = None
    postprocess_runtime: Optional[Path] = None
    postprocess_license_file: Optional[Path] = None
    model_assets_dir: Optional[Path] = None
    wma_root: Optional[Path] = None
    wma_atlas_dir: Optional[Path] = None
    wma_atlas: str = "org"
    wma_export_diffusion_measures: bool = False
    fiber_tract_measurements_cli: Optional[Path] = None
    tract_querier_root: Optional[Path] = None
    wmql_python_executable: Optional[Path] = None
    tractcloud_root: Optional[Path] = None
    tractcloud_python_executable: Optional[Path] = None
    tractcloud_data_dir: Optional[Path] = None


def run_needs_brain_mask(subject_root: Path, *, targets, subject_id: str, output_root=None,
                         brain_mask_backend='pnl_cnn', force=False, resume=True,
                         preprocessing_stages: Optional[str] = None) -> bool:
    """Common CLI/API mask prerequisite policy, including stale preprocessing outputs."""
    from shared.io_layout import subject_layout
    from shared.pipeline import resolve_subject_root_dir
    subject_root = resolve_subject_root_dir(subject_root, subject_id).expanduser().resolve()
    convertible = None
    if subject_root.is_file() or not (subject_root / 'input' / 'data.nii.gz').is_file():
        from shared.convertible_input import find_convertible_input
        convertible = find_convertible_input(subject_root)
        if convertible is not None:
            subject_root = convertible[2]
    input_dir = subject_root / 'input'
    raw = all((input_dir / name).is_file() for name in ('data.nii.gz', 'bvals', 'bvecs'))
    if not raw:
        from shared.dicom_input import is_dicom_root
        raw = is_dicom_root(subject_root) or convertible is not None
    from shared.target_closure import MASK_TARGETS
    mask_targets = set(MASK_TARGETS)
    has_conv_mask = bool(convertible and 'mask_path' in convertible[3])
    layout = subject_layout(subject_root, output_root=output_root)
    mask_file = input_dir / 'nodif_brain_mask.nii.gz'
    preproc_mask = layout.preproc / 'nodif_brain_mask.nii.gz'
    cached_mask = layout.cache / 'brain_mask' / 'nodif_brain_mask.nii.gz'
    has_any_mask = mask_file.is_file() or preproc_mask.is_file() or cached_mask.is_file() or has_conv_mask
    if preprocessing_stages is not None and str(preprocessing_stages).strip():
        from shared.algorithm_selection import PREPROCESSING, algorithms
        stages = algorithms(preprocessing_stages, PREPROCESSING, 'denoise,eddy,topup')
        has_user_mask = (mask_file.is_file() and not mask_file.with_name('nodif_brain_mask.manifest.json').is_file()) or has_conv_mask
        if not raw:
            return False
        if not has_user_mask:
            return bool(mask_targets.intersection(targets) or 'preprocessing' in targets)
        if 'preprocessing' in targets and 'brain_mask' in stages:
            stem = subject_id or subject_root.name
            preproc_dir = layout.preproc
            if not (preproc_dir / f'{stem}_dwi_final.nii.gz').is_file() and (layout.preproc_legacy / f'{stem}_dwi_final.nii.gz').is_file():
                preproc_dir = layout.preproc_legacy
            dwi, mask = preproc_dir / f'{stem}_dwi_final.nii.gz', preproc_dir / f'{stem}_brain_mask_final.nii.gz'
            files = (dwi, mask, preproc_dir / f'{stem}_dwi_final.bval', preproc_dir / f'{stem}_dwi_final.bvec')
            stale = force or not resume or not all(path.is_file() for path in files)
            if not stale:
                stale = mask.stat().st_mtime_ns < dwi.stat().st_mtime_ns
            return bool(stale)
        return False
    required = raw and bool(mask_targets.intersection(targets)) and not has_any_mask
    # W2a (D1): preprocessing always runs FSL eddy, so it always writes a new corrected DWI and needs a new mask.
    if raw and 'preprocessing' in targets and brain_mask_backend != 'provided':
        stem = subject_id or subject_root.name
        preproc_dir = layout.preproc
        if not (preproc_dir / f'{stem}_dwi_final.nii.gz').is_file() and (layout.preproc_legacy / f'{stem}_dwi_final.nii.gz').is_file():
            preproc_dir = layout.preproc_legacy
        dwi, mask = preproc_dir / f'{stem}_dwi_final.nii.gz', preproc_dir / f'{stem}_brain_mask_final.nii.gz'
        files = (dwi, mask, preproc_dir / f'{stem}_dwi_final.bval', preproc_dir / f'{stem}_dwi_final.bvec')
        stale = force or not resume or not all(path.is_file() for path in files)
        if not stale:
            stale = mask.stat().st_mtime_ns < dwi.stat().st_mtime_ns
        required = required or stale
    return bool(required)


@dataclass(frozen=True)
class EnvironmentDoctorResult:
    platform: str
    host_platform: str
    python_executable: str
    targets: tuple[str, ...]
    statuses: tuple[DependencyStatus, ...]
    target_statuses: tuple[TargetEnvironmentStatus, ...]
    blocker_count: int
    missing_python_packages: tuple[str, ...]
    missing_external_groups: tuple[str, ...]
    tracking_backend_blockers: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def runnable_targets(self) -> tuple[str, ...]:
        return tuple(item.target for item in self.target_statuses if item.status == "runnable")

    @property
    def blocked_targets(self) -> tuple[str, ...]:
        return tuple(item.target for item in self.target_statuses if item.status == "blocked")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "environment_doctor",
            "version": 1,
            "platform": self.platform,
            "host_platform": self.host_platform,
            "python_executable": self.python_executable,
            "targets": list(self.targets),
            "summary": {
                "blocker_count": self.blocker_count,
                "runnable_targets": list(self.runnable_targets),
                "blocked_targets": list(self.blocked_targets),
                "missing_python_packages": list(self.missing_python_packages),
                "missing_external_groups": list(self.missing_external_groups),
            },
            "target_statuses": [
                {
                    "target": item.target,
                    "status": item.status,
                    "missing_required": list(item.missing_required),
                    "missing_optional": list(item.missing_optional),
                }
                for item in self.target_statuses
            ],
            "dependencies": [
                {
                    "key": item.key,
                    "kind": item.kind,
                    "label": item.label,
                    "status": item.status,
                    "required": item.required,
                    "targets": list(item.targets),
                    "details": item.details,
                    "install_hint": item.install_hint,
                    "install_group": item.install_group,
                }
                for item in self.statuses
            ],
            "tracking_backend_blockers": self.tracking_backend_blockers,
        }


def _clean_targets(targets: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(target.strip().lower() for target in targets if target and target.strip()))


def _resolve_path(path: Optional[Path]) -> Optional[Path]:
    return path.expanduser().resolve() if path is not None else None


def _resolve_interpreter(path: Optional[Path]) -> Optional[Path]:
    return interpreter_path(path) if path is not None else None


def _merge_spec(existing: DependencySpec, incoming: DependencySpec) -> DependencySpec:
    targets = tuple(dict.fromkeys((*existing.targets, *incoming.targets)))
    return DependencySpec(
        key=existing.key,
        kind=existing.kind,
        label=existing.label,
        required=existing.required or incoming.required,
        targets=targets,
        python_import=existing.python_import or incoming.python_import,
        python_package=existing.python_package or incoming.python_package,
        python_install_requirement=existing.python_install_requirement or incoming.python_install_requirement,
        python_executable=existing.python_executable or incoming.python_executable,
        python_path_entries=tuple(dict.fromkeys((*existing.python_path_entries, *incoming.python_path_entries))),
        device=existing.device or incoming.device,
        command=existing.command or incoming.command,
        bin_dir=existing.bin_dir or incoming.bin_dir,
        env_vars=tuple(dict.fromkeys((*existing.env_vars, *incoming.env_vars))),
        path=existing.path or incoming.path,
        path_kind=existing.path_kind,
        discovery_source=existing.discovery_source or incoming.discovery_source,
        common_paths=tuple(dict.fromkeys((*existing.common_paths, *incoming.common_paths))),
        install_group=existing.install_group or incoming.install_group,
        notes=existing.notes or incoming.notes,
    )


def _put(specs: dict[str, DependencySpec], spec: DependencySpec) -> None:
    existing = specs.get(spec.key)
    specs[spec.key] = _merge_spec(existing, spec) if existing else spec


def _python(
    specs: dict[str, DependencySpec],
    *,
    target: str,
    import_name: str,
    package: str,
    install_requirement: Optional[str] = None,
    required: bool = True,
    python_executable: Optional[Path] = None,
    python_path_entries: tuple[Path, ...] = (),
    install_group: str = "python",
    notes: str = "",
    key: Optional[str] = None,
    label: Optional[str] = None,
) -> None:
    _put(
        specs,
        DependencySpec(
            key=key or f"python:{import_name}",
            kind="python",
            label=label or import_name,
            required=required,
            targets=(target,),
            python_import=import_name,
            python_package=package,
            python_install_requirement=install_requirement or package,
            python_executable=_resolve_interpreter(python_executable),
            python_path_entries=tuple(path.expanduser().resolve() for path in python_path_entries),
            discovery_source="python",
            install_group=install_group,
            notes=notes,
        ),
    )


def _command(
    specs: dict[str, DependencySpec],
    *,
    target: str,
    command: str,
    group: str,
    bin_dir: Optional[Path] = None,
    required: bool = True,
    notes: str = "",
) -> None:
    _put(
        specs,
        DependencySpec(
            key=f"command:{command}",
            kind="command",
            label=command,
            required=required,
            targets=(target,),
            command=command,
            bin_dir=_resolve_path(bin_dir),
            discovery_source="user setting" if bin_dir is not None else "",
            install_group=group,
            notes=notes,
        ),
    )


def _device(
    specs: dict[str, DependencySpec],
    *,
    target: str,
    device: str,
    python_executable: Optional[Path] = None,
    required: bool = True,
) -> None:
    normalized = (device or "cpu").strip().lower()
    if normalized in {"", "cpu"}:
        return
    _put(
        specs,
        DependencySpec(
            key=f"device:{target}:{normalized}",
            kind="device",
            label=f"{target} requested device {normalized}",
            required=required,
            targets=(target,),
            python_executable=_resolve_interpreter(python_executable),
            device=normalized,
            discovery_source="device",
            install_group="device",
            notes="Requested GPU/accelerator device must be visible to the selected Python torch runtime.",
        ),
    )


def _env(
    specs: dict[str, DependencySpec],
    *,
    target: str,
    key: str,
    label: str,
    env_vars: tuple[str, ...],
    group: str,
    required: bool = True,
    notes: str = "",
    resolved_path: Optional[Path] = None,
    path_kind: str = "dir",
    discovery_source: str = "",
) -> None:
    _put(
        specs,
        DependencySpec(
            key=f"env:{key}",
            kind="env",
            label=label,
            required=required,
            targets=(target,),
            env_vars=env_vars,
            path=resolved_path,
            path_kind=path_kind,
            discovery_source=discovery_source or "environment",
            install_group=group,
            notes=notes,
        ),
    )


def _setting(
    specs: dict[str, DependencySpec],
    *,
    target: str,
    key: str,
    label: str,
    group: str,
    required: bool = True,
    notes: str = "",
) -> None:
    _put(
        specs,
        DependencySpec(
            key=f"setting:{key}",
            kind="setting",
            label=label,
            required=required,
            targets=(target,),
            discovery_source="setting",
            install_group=group,
            notes=notes,
        ),
    )


def _path(
    specs: dict[str, DependencySpec],
    *,
    target: str,
    key: str,
    label: str,
    path: Path,
    path_kind: str,
    group: str,
    required: bool = True,
    notes: str = "",
    discovery_source: str = "user setting",
    common_paths: tuple[Path, ...] = (),
) -> None:
    _put(
        specs,
        DependencySpec(
            key=f"path:{key}",
            kind="path",
            label=label,
            required=required,
            targets=(target,),
            path=path.expanduser().resolve(),
            path_kind=path_kind,
            discovery_source=discovery_source,
            common_paths=tuple(candidate.expanduser() for candidate in common_paths),
            install_group=group,
            notes=notes,
        ),
    )


def _add_core_python(specs: dict[str, DependencySpec], target: str) -> None:
    for import_name, package in (
        ("numpy", "numpy"),
        ("nibabel", "nibabel>=5.0"),
    ):
        _python(specs, target=target, import_name=import_name, package=package)


def _add_dipy_stack(specs: dict[str, DependencySpec], target: str) -> None:
    _add_core_python(specs, target)
    # Slicer 5.6 embeds Python 3.9.  DIPY 1.11+ requires Python 3.10,
    # while the APIs used by this extension are available in DIPY 1.10.
    _python(specs, target=target, import_name="dipy", package="dipy>=1.10,<1.13")


def _add_slicer_python_runtime(specs: dict[str, DependencySpec], target: str) -> None:
    """Standalone pure-Python DTI & ITK registration dependencies (replaces Slicer core runtime)."""
    _python(specs, target=target, import_name="nrrd", package="pynrrd>=1.0.0")
    _python(specs, target=target, import_name="SimpleITK", package="SimpleITK>=2.2.0")


def _add_deep_learning_stack(specs: dict[str, DependencySpec], target: str) -> None:
    for import_name, package in (
        ("torch", "torch>=2.0.0"),
        ("torchvision", "torchvision"),
    ):
        _python(
            specs,
            target=target,
            import_name=import_name,
            package=package,
            notes="Inside Slicer, prefer installing torch via the Slicer PyTorch extension.",
        )


def _add_mrtrix_commands(
    specs: dict[str, DependencySpec],
    target: str,
    commands: tuple[str, ...],
    bin_dir: Optional[Path],
) -> None:
    for name in commands:
        _command(specs, target=target, command=name, group="mrtrix", bin_dir=bin_dir)


def _env_path(*names: str) -> Optional[Path]:
    for name in names:
        value = os.environ.get(name)
        if value:
            return Path(value).expanduser().resolve()
    return None


def _env_path_with_source(*names: str, resolve: bool = True) -> tuple[Optional[Path], str]:
    for name in names:
        value = os.environ.get(name)
        if value:
            return (Path(value).expanduser().resolve() if resolve else interpreter_path(value)), f"env:{name}"
    return None, ""


def _env_command_dirs(group: str) -> tuple[tuple[Path, str], ...]:
    candidates: list[tuple[Path, str]] = []

    def add_dir(env_name: str, *, child: Optional[str] = None) -> None:
        value = os.environ.get(env_name)
        if not value:
            return
        path = Path(value).expanduser().resolve()
        candidates.append(((path / child).resolve() if child else path, f"env:{env_name}"))

    if group == "mrtrix":
        for env_name in ("SLICERDSPACE_MRTRIX_BIN_DIR", "MRTRIX_BIN_DIR"):
            add_dir(env_name)
        for env_name in ("SLICERDSPACE_MRTRIX_HOME", "MRTRIX_HOME", "MRTRIX3_HOME"):
            add_dir(env_name, child="bin")
    elif group == "fsl":
        for env_name in ("SLICERDSPACE_FSL_BIN_DIR", "FSL_BIN_DIR"):
            add_dir(env_name)
        add_dir("FSLDIR", child="bin")
    elif group == "freesurfer":
        for env_name in ("SLICERDSPACE_FREESURFER_HOME", "FREESURFER_HOME"):
            add_dir(env_name, child="bin")
    elif group == "wma":
        for env_name in ("SLICERDSPACE_WMA_ROOT", "WMA_ROOT"):
            add_dir(env_name, child="bin")
            add_dir(env_name, child="utilities")
    return tuple(candidates)


def _safe_home() -> Optional[Path]:
    for env_name in ("HOME", "USERPROFILE"):
        value = os.environ.get(env_name)
        if value:
            return Path(value)
    try:
        return Path.home()
    except RuntimeError:
        return None


def _current_user_names() -> tuple[str, ...]:
    names: list[str] = []
    home = _safe_home()
    for value in (os.environ.get("USER"), os.environ.get("USERNAME"), home.name if home else None):
        if value:
            names.append(value)
    return tuple(dict.fromkeys(names))


def _local_software_roots() -> tuple[Path, ...]:
    homes: list[Path] = []
    home = _safe_home()
    if home is not None:
        homes.append(home)
    env_home = os.environ.get("HOME")
    if env_home and Path(env_home) not in homes:
        homes.insert(0, Path(env_home))
    roots: list[Path] = []
    for home in homes:
        roots.extend(
            [
                home,
                home / "software",
                home / "Software",
            ]
        )
    for user_name in _current_user_names():
        roots.extend(
            [
                Path("/data") / user_name,
                Path("/data") / user_name / "software",
                Path("/data") / user_name / "Software",
            ]
        )
    for shared_root in (Path("/data"), Path("/Users"), Path("C:/Users")):
        try:
            if not shared_root.exists() or not shared_root.is_dir():
                continue
            for child in shared_root.iterdir():
                roots.extend(
                    [
                        child,
                        child / "software",
                        child / "Software",
                    ]
                )
        except Exception:
            continue
    return tuple(dict.fromkeys(root.expanduser() for root in roots))


def _common_freesurfer_homes(platform_name: Optional[str] = None) -> tuple[Path, ...]:
    candidates: list[Path] = [
        Path("/usr/local/freesurfer"),
        Path("/opt/freesurfer"),
        Path("/Applications/freesurfer"),
    ]
    for root in _local_software_roots():
        candidates.extend(
            [
                root / "freesurfer",
                root / "FreeSurfer",
            ]
        )
    if platform_name == "Darwin":
        candidates.extend(
            [
                Path("/Applications/freesurfer"),
                Path("/Applications/FreeSurfer"),
            ]
        )
        home = _safe_home()
        if home is not None:
            candidates.extend(
                [
                    home / "Applications" / "freesurfer",
                    home / "Applications" / "FreeSurfer",
                ]
            )
    if platform_name == "Windows":
        candidates.extend(
            [
                Path("C:/freesurfer"),
                Path("C:/FreeSurfer"),
                Path("C:/Program Files/FreeSurfer"),
                Path("C:/Program Files (x86)/FreeSurfer"),
            ]
        )
    # Deduplicate by the rendered candidate, not host ``Path`` equality.
    # WindowsPath compares case-insensitively, which otherwise drops the
    # distinct macOS ``freesurfer``/``FreeSurfer`` locations when a Darwin
    # environment is inspected or tested from Windows.
    unique: dict[str, Path] = {}
    for candidate in candidates:
        expanded = candidate.expanduser()
        unique.setdefault(expanded.as_posix(), expanded)
    return tuple(unique.values())


def _is_freesurfer_home(path: Path) -> bool:
    return (
        path.is_dir()
        and any((path / "bin" / name).is_file() for name in ("recon-all", "mri_surf2surf"))
        and (path / "subjects" / "fsaverage").is_dir()
    )


def _resolve_freesurfer_home_with_source(platform_name: Optional[str] = None) -> tuple[Optional[Path], str, list[str]]:
    checked: list[str] = []
    for env_name in ("SLICERDSPACE_FREESURFER_HOME", "FREESURFER_HOME"):
        value = os.environ.get(env_name)
        if not value:
            continue
        candidate = Path(value).expanduser().resolve()
        checked.append(candidate.as_posix())
        if _is_freesurfer_home(candidate):
            return candidate, f"env:{env_name}", checked

    for executable in ("recon-all", "mri_surf2surf"):
        found = shutil.which(executable)
        if found:
            candidate = Path(found).expanduser().resolve().parent.parent
            checked.append(candidate.as_posix())
            if _is_freesurfer_home(candidate):
                return candidate, "PATH", checked

    for candidate in _common_freesurfer_homes(platform_name):
        checked.append(candidate.as_posix())
        if _is_freesurfer_home(candidate):
            return candidate.resolve(), "common path", checked

    return None, "not found", checked


def resolve_freesurfer_home() -> Optional[Path]:
    """Return an auto-discovered FreeSurfer home, if one is available."""

    resolved, _, _ = _resolve_freesurfer_home_with_source(platform.system() or "unknown")
    return resolved


def _common_command_dirs(group: str, platform_name: str) -> tuple[Path, ...]:
    candidates: list[Path] = []
    if group == "mrtrix":
        candidates.extend(
            [
                Path("/usr/local/mrtrix3/bin"),
                Path("/usr/local/MRtrix3/bin"),
                Path("/opt/mrtrix3/bin"),
                Path("/opt/MRtrix3/bin"),
                Path("/usr/lib/mrtrix3/bin"),
                Path("/usr/libexec/mrtrix3/bin"),
                Path("/usr/local/bin"),
                Path("/opt/homebrew/bin"),
            ]
        )
        for root in _local_software_roots():
            candidates.extend(
                [
                    root / "mrtrix3" / "bin",
                    root / "MRtrix3" / "bin",
                    root / "mrtrix" / "bin",
                    root / "mrtrix3_env" / "bin",
                ]
            )
        if platform_name == "Darwin":
            candidates.append(Path("/Applications/MRtrix3.app/Contents/bin"))
            home = _safe_home()
            if home is not None:
                candidates.append(home / "Applications" / "MRtrix3.app" / "Contents" / "bin")
        if platform_name == "Windows":
            candidates.extend(
                [
                    Path("C:/Program Files/MRtrix3/bin"),
                    Path("C:/Program Files (x86)/MRtrix3/bin"),
                ]
            )
    elif group == "fsl":
        candidates.extend(
            [
                Path("/usr/local/fsl/bin"),
                Path("/opt/fsl/bin"),
                Path("/usr/local/fsl/share/fsl/bin"),
                Path("/opt/fsl/share/fsl/bin"),
                Path("/usr/share/fsl/6.0/bin"),
            ]
        )
        for root in _local_software_roots():
            candidates.extend(
                [
                    root / "fsl" / "bin",
                    root / "FSL" / "bin",
                    root / "fsl" / "share" / "fsl" / "bin",
                ]
            )
        if platform_name == "Windows":
            candidates.extend(
                [
                    Path("C:/fsl/bin"),
                    Path("C:/Program Files/FSL/bin"),
                    Path("C:/Program Files (x86)/FSL/bin"),
                ]
            )
        if platform_name == "Darwin":
            candidates.append(Path("/Applications/fsl/bin"))
            home = _safe_home()
            if home is not None:
                candidates.append(home / "Applications" / "fsl" / "bin")
    elif group == "freesurfer":
        candidates.extend(home / "bin" for home in _common_freesurfer_homes(platform_name))
    elif group == "wma":
        if platform_name != "Windows":
            from shared.backend_sources import available_source

            prepared_wma = available_source("wma")
            if prepared_wma is not None:
                candidates.extend([prepared_wma / "bin", prepared_wma / "utilities"])
        candidates.extend(
            [
                Path("/usr/local/whitematteranalysis/bin"),
                Path("/opt/whitematteranalysis/bin"),
                Path("/usr/local/WhiteMatterAnalysis/bin"),
                Path("/opt/WhiteMatterAnalysis/bin"),
            ]
        )
        for root in _local_software_roots():
            candidates.extend(
                [
                    root / "whitematteranalysis" / "bin",
                    root / "WhiteMatterAnalysis" / "bin",
                    root / "whitematteranalysis" / "utilities",
                    root / "WhiteMatterAnalysis" / "utilities",
                ]
            )
    if platform_name == "Darwin":
        candidates.extend([Path("/opt/homebrew/bin"), Path("/usr/local/bin")])
    return tuple(dict.fromkeys(path for path in candidates if path))


def _common_checkout_roots(name: str, platform_name: str) -> tuple[Path, ...]:
    candidates: list[Path] = []
    home = _safe_home()
    work_roots: list[Path] = []
    if home is not None:
        work_roots.extend(
            [
                home,
                home / "src",
                home / "workspace",
                home / "code",
                home / "projects",
            ]
        )
    for root in _local_software_roots():
        work_roots.extend([root, root / "src", root / "workspace", root / "code", root / "projects"])
    if platform_name == "Darwin":
        work_roots.append(Path("/Applications"))
        if home is not None:
            work_roots.append(home / "Applications")
    if platform_name == "Windows":
        work_roots.extend(
            [
                Path("C:/Program Files"),
                Path("C:/Program Files (x86)"),
            ]
        )
        if home is not None:
            work_roots.append(home / "AppData" / "Local")
    unique_roots = tuple(dict.fromkeys(path.expanduser() for path in work_roots))

    if name == "tract_querier":
        suffixes = ("tract_querier", "TractQuerier")
    elif name == "wma":
        suffixes = ("whitematteranalysis", "WhiteMatterAnalysis")
    elif name == "tractcloud":
        suffixes = ("TractCloud", "tractcloud")
    else:
        suffixes = ()
    for root in unique_roots:
        for suffix in suffixes:
            candidates.append(root / suffix)
    return tuple(dict.fromkeys(candidates))


def _repo_checkout_roots(repo_root: Path, name: str) -> tuple[Path, ...]:
    resolved_root = repo_root.expanduser().resolve()
    if name == "tract_querier":
        suffixes = (
            ("third_party", "tract_querier"),
            ("third_party", "TractQuerier"),
        )
    elif name == "wma":
        suffixes = (
            ("third_party", "whitematteranalysis"),
            ("third_party", "WhiteMatterAnalysis"),
        )
    elif name == "tractcloud":
        suffixes = (
            ("third_party", "TractCloud"),
            ("third_party", "tractcloud"),
        )
    else:
        suffixes = ()

    candidates: list[Path] = []
    from shared.backend_sources import available_source
    profile = {'tract_querier': 'wmql', 'wma': 'wma', 'tractcloud': 'tractcloud'}.get(name)
    owned = available_source(profile) if profile and not (name == 'wma' and platform.system() == 'Windows') else None
    if owned is not None:
        candidates.append(owned)
    # ``Path.parents`` only gained slice support in Python 3.10.  Slicer 5.6
    # embeds Python 3.9, so materialize the sequence before taking the nearby
    # checkout roots.
    search_roots = [resolved_root, *list(resolved_root.parents)[:4]]
    for base in search_roots:
        for suffix in suffixes:
            candidates.append(base.joinpath(*suffix))
    return tuple(dict.fromkeys(candidates))


def _common_wma_atlas_dirs(platform_name: str) -> tuple[Path, ...]:
    candidates: list[Path] = []
    for root in _common_checkout_roots("wma", platform_name):
        candidates.extend(
            [
                root / "ORG-Atlases",
                root / "ORG_atlas",
                root / "atlas",
                root / "data",
            ]
        )
    for root in _local_software_roots():
        candidates.extend(
            [
                root / "ORG-Atlases",
                root / "ORG_atlas",
                root / "wma_atlas",
                root / "WMA_atlas",
            ]
        )
    return tuple(dict.fromkeys(candidates))


def _first_existing_path(candidates: Iterable[Path], *, kind: str) -> tuple[Optional[Path], tuple[str, ...]]:
    checked: list[str] = []
    for candidate in candidates:
        resolved = candidate.expanduser()
        checked.append(resolved.as_posix())
        try:
            if kind == "file" and resolved.is_file():
                return resolved.resolve(), tuple(checked)
            if kind == "dir" and resolved.is_dir():
                return resolved.resolve(), tuple(checked)
            if kind == "nonempty_dir" and resolved.is_dir() and any(resolved.iterdir()):
                return resolved.resolve(), tuple(checked)
        except OSError:
            continue
    return None, tuple(checked)


def _command_path_candidates(directory: Path, command: str, platform_name: str) -> tuple[Path, ...]:
    candidates = [directory / command]
    if platform_name == "Windows" and not Path(command).suffix:
        candidates.extend(directory / f"{command}{suffix}" for suffix in (".exe", ".cmd", ".bat"))
    return tuple(dict.fromkeys(candidates))


def _resolve_command_with_source(spec: DependencySpec, platform_name: str) -> tuple[Optional[str], str, list[str]]:
    assert spec.command
    checked: list[str] = []

    if spec.bin_dir is not None:
        for user_candidate in _command_path_candidates(spec.bin_dir, spec.command, platform_name):
            checked.append(user_candidate.as_posix())
            try:
                if user_candidate.is_file():
                    return user_candidate.as_posix(), "user setting", checked
            except OSError:
                pass

    for directory, source in _env_command_dirs(spec.install_group):
        for candidate in _command_path_candidates(directory, spec.command, platform_name):
            checked.append(candidate.as_posix())
            try:
                if candidate.is_file():
                    return candidate.as_posix(), source, checked
            except OSError:
                continue

    found = shutil.which(spec.command)
    if found is not None:
        return found, "PATH", checked

    for directory in (*spec.common_paths, *_common_command_dirs(spec.install_group, platform_name)):
        for candidate in _command_path_candidates(directory, spec.command, platform_name):
            checked.append(candidate.as_posix())
            try:
                if candidate.is_file():
                    return candidate.as_posix(), "common path", checked
            except OSError:
                continue

    return None, "not found", checked


def _tractcloud_pythonpath(root: Path) -> Path:
    src_dir = root / "src"
    return src_dir if (src_dir / "tractcloud").is_dir() else root


def _python_install_requirement_for_import(import_name: str) -> str:
    if import_name == "tract_querier":
        return "git+https://github.com/demianw/tract_querier.git"
    return import_name


def _resource_root(config: EnvironmentDoctorConfig) -> Path:
    return config.repo_root.expanduser().resolve()


def _model_asset_spec_path(config: EnvironmentDoctorConfig, relative: str) -> tuple[Path, tuple[Path, ...], str]:
    """Resolve one model asset for a dependency spec, without letting a
    tampered/corrupt file abort the whole environment-doctor scan.

    A ``ModelAssetIntegrityError`` here must become one "missing" dependency
    item with an actionable note, not an unhandled exception that prevents
    every other target's dependency check from running too. The returned
    placeholder path is guaranteed not to exist, so the resulting
    DependencySpec correctly reports "not found" rather than accidentally
    resolving to an unrelated real path. On failure, ``common_paths`` is
    also returned empty: ``_check_spec()``'s own common-path fallback
    accepts the first *existing* candidate with no sha256 check of its own,
    so leaving the (still unverified) candidate list in place would let
    that fallback silently re-accept the very file that just failed
    verification.
    """

    repo_root = _resource_root(config)
    explicit_root = _resolve_path(config.model_assets_dir)
    candidates = model_asset_candidates(relative, repo_root=repo_root, explicit_root=explicit_root)
    resolved, error = model_asset_path_or_none(relative, repo_root=repo_root, explicit_root=explicit_root)
    if error is not None:
        placeholder = repo_root / (relative + ".integrity-check-failed")
        notes = (
            f"Integrity check failed: {error} Delete the file and re-download it with "
            "scripts/download_model_assets.py (or the Slicer UI's model-asset download button)."
        )
        from shared.model_assets import OTHER_RELEASE_MARKER

        if "is incomplete" in str(error) or OTHER_RELEASE_MARKER in str(error):
            # LE-2: an incomplete weights folder names the missing files and the 'Install models' action.
            # A bundled copy of another model release names the download; "delete the file" does not fit it.
            notes = str(error)
        return placeholder, (), notes
    if resolved is not None and relative.endswith("weights") and resolved.is_dir():
        # LE-2: an explicit asset root skips the resolver check; a weights folder with only some of the
        # manifest-recorded files (interrupted download) must still read as "missing" in the doctor.
        from shared.model_assets import (
            _load_asset_manifest_records,
            incomplete_asset_message,
            incomplete_manifest_files,
        )

        depth = len(Path(relative).parts)
        problems = incomplete_manifest_files(
            resolved.parents[depth - 1], relative, _load_asset_manifest_records(repo_root)
        )
        if problems:
            return repo_root / (relative + ".incomplete"), (), incomplete_asset_message(resolved, problems)
    return resolved, candidates, ""


def _effective_platform_name(config: EnvironmentDoctorConfig) -> str:
    if config.platform_name and config.platform_name.strip():
        return config.platform_name.strip()
    if sys.platform == "darwin":
        return "Darwin"
    if sys.platform == "win32":
        return "Windows"
    if sys.platform.startswith("linux"):
        return "Linux"
    return (platform.system() or "unknown").strip() or "unknown"


def _apply_default_python(
    specs: Iterable[DependencySpec],
    python_executable: Optional[Path],
    python_path_entries: Iterable[Path] = (),
) -> tuple[DependencySpec, ...]:
    default_python = _resolve_interpreter(python_executable)
    default_python_paths = tuple(
        dict.fromkeys(path.expanduser().resolve() for path in python_path_entries if path)
    )
    if default_python is None and not default_python_paths:
        return tuple(specs)
    updated: list[DependencySpec] = []
    for spec in specs:
        if spec.kind in {"python", "device"}:
            spec_python = _resolve_interpreter(spec.python_executable)
            uses_default_python = spec_python is None or spec_python == default_python
            inherited_python_paths = default_python_paths if uses_default_python else ()
            updated.append(
                DependencySpec(
                    key=spec.key,
                    kind=spec.kind,
                    label=spec.label,
                    required=spec.required,
                    targets=spec.targets,
                    python_import=spec.python_import,
                    python_package=spec.python_package,
                    python_install_requirement=spec.python_install_requirement,
                    python_executable=spec_python or default_python,
                    python_path_entries=tuple(
                        dict.fromkeys((*inherited_python_paths, *spec.python_path_entries))
                    ),
                    device=spec.device,
                    command=spec.command,
                    bin_dir=spec.bin_dir,
                    env_vars=spec.env_vars,
                    path=spec.path,
                    path_kind=spec.path_kind,
                    discovery_source=spec.discovery_source,
                    common_paths=spec.common_paths,
                    install_group=spec.install_group,
                    notes=spec.notes,
                )
            )
        else:
            updated.append(spec)
    return tuple(updated)


def resolve_config_python_executable(config: EnvironmentDoctorConfig) -> Path:
    from shared.python_environment import resolve_python_executable

    return resolve_python_executable(
        python_executable=config.python_executable,
        python_environment=config.python_environment,
        conda_executable=config.conda_executable,
    )


def _add_native_preprocessing_dependencies(specs, config, platform_name):
    from preprocessing.fsl_runtime import FSL_COMMANDS, REVERSE_FSL_COMMANDS, inspect_native_fsl_runtime

    runtime = inspect_native_fsl_runtime(
        config.preprocessing_mrtrix_bin_dir or config.mrtrix_bin_dir,
        config.preprocessing_fsl_bin_dir,
        reverse_phase=config.preprocessing_reverse_phase,
        platform=platform_name,
    )
    files = dict(runtime["commands"])
    if config.preprocessing_reverse_phase:
        files["topup_config"] = runtime["topup_config"]
    fsl_names = (*FSL_COMMANDS, *REVERSE_FSL_COMMANDS, "topup_config")
    for name, path in files.items():
        fsl = name in fsl_names
        key = "native_preprocessing_" + name
        label = {"eddy": "eddy_cpu", "topup_config": "FSL topup configuration (b02b0.cnf)"}.get(name, name)
        group = "native-fsl" if fsl else "native-mrtrix"
        if path:
            _path(specs, target="preprocessing", key=key, label=label, path=Path(path),
                  path_kind="file", group=group, discovery_source="native runtime")
        else:
            flag = "--preprocessing-fsl-bin-dir" if fsl else "--preprocessing-mrtrix-bin-dir"
            note = (f"Set {flag} to the bin directory of a native runtime with {label}. "
                    "This route needs host executables and their matching data.")
            _setting(specs, target="preprocessing", key=key, label=label, group=group, notes=note)


def build_dependency_specs(config: EnvironmentDoctorConfig) -> tuple[DependencySpec, ...]:
    from shared.algorithm_selection import algorithms
    tracking = algorithms(config.tractography_backend)
    if len(tracking) > 1:
        combined = {}
        for backend in tracking:
            for spec in build_dependency_specs(replace(config, tractography_backend=backend)):
                _put(combined, spec)
        return tuple(combined.values())
    targets = _clean_targets(config.targets)
    specs: dict[str, DependencySpec] = {}
    repo_root = _resource_root(config)
    platform_name = _effective_platform_name(config)

    for target in targets:
        if target == "validation":
            _add_core_python(specs, target)
            _python(specs, target=target, import_name="SimpleITK", package="SimpleITK")

        if target == "preprocessing":
            from shared.preprocessing_route import resolve_preprocessing_execution_backend

            stages_text = (config.preprocessing_stages or "").strip()
            if stages_text:
                from shared.algorithm_selection import PREPROCESSING, algorithms
                chosen_preproc = algorithms(stages_text, PREPROCESSING, "denoise,eddy,topup")
                need_denoise = "denoise" in chosen_preproc
                need_eddy = "eddy" in chosen_preproc or ("topup" in chosen_preproc and config.preprocessing_reverse_phase)
                effective_reverse = config.preprocessing_reverse_phase and ("topup" in chosen_preproc)
            else:
                need_denoise = True
                need_eddy = True
                effective_reverse = config.preprocessing_reverse_phase
            if need_denoise:
                _add_dipy_stack(specs, target)
            else:
                _add_core_python(specs, target)
            if not need_eddy:
                continue
            effective_cfg = replace(config, preprocessing_reverse_phase=effective_reverse)
            if resolve_preprocessing_execution_backend(config.preprocessing_execution_backend) == "native":
                _add_native_preprocessing_dependencies(specs, effective_cfg, platform_name)
                continue
            _add_mrtrix_commands(
                specs,
                target,
                ("dwifslpreproc", "dwi2mask"),
                config.preprocessing_mrtrix_bin_dir or config.mrtrix_bin_dir,
            )
            for command in ("eddy", "topup"):
                _command(
                    specs,
                    target=target,
                    command=command,
                    group="fsl",
                    bin_dir=config.preprocessing_fsl_bin_dir,
                )

        if target in {"microstructure", "microstructure_freewater", "microstructure_dki", "tractography"} and (
            target in {"microstructure", "microstructure_freewater", "microstructure_dki"} or config.tractography_backend == "dti_det"
        ):
            _add_dipy_stack(specs, target)
            if target != "microstructure_dki":
                _add_slicer_python_runtime(specs, target)

        # Native DTI scalar export converts Teem NRRD outputs to NIfTI with pynrrd.
        # Include it in preparation, even when no anatomical model was selected.
        if target in {"microstructure", "microstructure_freewater", "microstructure_dki", "microstructure_noddi"} or (
                target == "tractography" and config.tractography_backend == "dti_det"):
            _python(specs, target=target, import_name="nrrd", package="pynrrd")

        if target == "microstructure_noddi":
            _add_core_python(specs, target)
            _python(specs, target=target, import_name="amico", package="dmri-amico")
            _add_slicer_python_runtime(specs, target)

        if target == "segmentation":
            _add_core_python(specs, target)
            _add_slicer_python_runtime(specs, target)
            for import_name, package in (("scipy", "scipy"), ("nrrd", "pynrrd")):
                _python(specs, target=target, import_name=import_name, package=package)
            _add_deep_learning_stack(specs, target)
            _device(specs, target=target, device=config.ddseg_device, python_executable=config.python_executable)
            ddseg_weights, ddseg_candidates, ddseg_notes = _model_asset_spec_path(config, "segmentation/weights")
            _path(
                specs,
                target=target,
                key="ddseg_weights",
                label="DDSeg weights directory",
                path=ddseg_weights,
                path_kind="nonempty_dir",
                group="model-resources",
                notes=ddseg_notes,
                discovery_source="model asset root",
                common_paths=ddseg_candidates,
            )

        if target == "parcellation":
            _add_core_python(specs, target)
            _add_slicer_python_runtime(specs, target)
            for import_name, package in (
                ("SimpleITK", "SimpleITK"),
                ("scipy", "scipy"),
                ("nrrd", "pynrrd"),
                ("skimage", "scikit-image"),
                ("h5py", "h5py"),
                ("plumbum", "plumbum"),
            ):
                _python(specs, target=target, import_name=import_name, package=package)
            _add_deep_learning_stack(specs, target)
            ddparcel_weights, ddparcel_candidates, ddparcel_notes = _model_asset_spec_path(config, "parcellation/weights")
            _path(
                specs,
                target=target,
                key="ddparcel_weights",
                label="DDParcel weights directory",
                path=ddparcel_weights,
                path_kind="nonempty_dir",
                group="model-resources",
                notes=ddparcel_notes,
                discovery_source="model asset root",
                common_paths=ddparcel_candidates,
            )

        if target == "surface":
            _add_core_python(specs, target)
            _add_slicer_python_runtime(specs, target)
            for import_name, package in (
                ("SimpleITK", "SimpleITK"),
                ("scipy", "scipy"),
                ("trimesh", "trimesh"),
                ("rtree", "rtree"),
            ):
                _python(specs, target=target, import_name=import_name, package=package)
            _add_deep_learning_stack(specs, target)
            _device(specs, target=target, device=config.surface_device, python_executable=config.python_executable)
            template_path, template_candidates, template_notes = _model_asset_spec_path(
                config, "surface/template/ddsurfer_lh_template.obj"
            )
            atlas_path, atlas_candidates, atlas_notes = _model_asset_spec_path(
                config, "surface/template/100HCP-population-mean-T2-1mm.nii.gz"
            )
            checkpoint_path, checkpoint_candidates, checkpoint_notes = _model_asset_spec_path(
                config, "surface/weights/manifest.json"
            )
            _path(
                specs,
                target=target,
                key="ddsurfer_template",
                label="DDSurfer transformed left template",
                path=template_path,
                path_kind="file",
                group="model-resources",
                notes=template_notes,
                discovery_source="model asset root",
                common_paths=template_candidates,
            )
            _path(
                specs,
                target=target,
                key="ddsurfer_atlas_t2",
                label="DDSurfer registration atlas",
                path=atlas_path,
                path_kind="file",
                group="model-resources",
                notes=atlas_notes,
                discovery_source="model asset root",
                common_paths=atlas_candidates,
            )
            _path(
                specs,
                target=target,
                key="ddsurfer_checkpoints",
                label="DDSurfer model release manifest",
                path=checkpoint_path,
                path_kind="file",
                group="model-resources",
                notes=checkpoint_notes,
                discovery_source="model asset root",
                common_paths=checkpoint_candidates,
            )
            for relative in (
                'surface/template/ddsurfer_rh_template.obj', 'surface/weights/SHA256SUMS',
                'surface/weights/ddsurfer_lh_wm.pt', 'surface/weights/ddsurfer_rh_wm.pt',
                'surface/weights/ddsurfer_lh_pial.pt', 'surface/weights/ddsurfer_rh_pial.pt',
            ):
                path, candidates, notes = _model_asset_spec_path(config, relative)
                _path(specs, target=target, key='ddsurfer_' + Path(relative).name.replace('.', '_'),
                      label='DDSurfer ' + Path(relative).name, path=path, path_kind='file',
                      group='model-resources', notes=notes, discovery_source='model asset root',
                      common_paths=candidates)

        if target == "surface_postprocess":
            _add_core_python(specs, target)
            _python(specs, target=target, import_name="SimpleITK", package="SimpleITK")
            _python(specs, target=target, import_name="trimesh", package="trimesh")
            _python(specs, target=target, import_name="rtree", package="rtree")
            from shared.surface_runtime import resolve_surface_runtime
            try:
                surface_backend, freesurfer_home = resolve_surface_runtime(config.postprocess_runtime, config.postprocess_freesurfer_home)
            except (OSError, ValueError):
                surface_backend, freesurfer_home = 'native', None
            if surface_backend == 'freesurfer':
                _env(
                    specs,
                    target=target,
                    key="freesurfer_home",
                    label="FREESURFER_HOME",
                    env_vars=("SLICERDSPACE_FREESURFER_HOME", "FREESURFER_HOME"),
                    group="freesurfer",
                    required=config.postprocess_freesurfer_home is None,
                    notes="Can also be supplied with --postprocess-freesurfer-home.",
                    resolved_path=freesurfer_home,
                    discovery_source=("user setting" if config.postprocess_freesurfer_home is not None
                                      else _resolve_freesurfer_home_with_source(platform_name)[1]),
                )
                for command in (
                    "mris_sphere",
                    "mris_curvature",
                    "mris_inflate",
                    "mris_register",
                    "mri_label2label",
                    "mri_surf2surf",
                ):
                    _command(
                        specs,
                        target=target,
                        command=command,
                        group="freesurfer",
                        bin_dir=freesurfer_home / "bin" if config.postprocess_freesurfer_home is not None else None,
                    )
                metric_home = freesurfer_home or _resolve_freesurfer_home_with_source(platform_name)[0]
                modern = ((metric_home / "bin" / "mris_place_surface") if metric_home
                          else Path(shutil.which("mris_place_surface") or "/nonexistent/mris_place_surface"))
                _command(specs, target=target,
                         command="mris_place_surface" if modern.is_file() and os.access(modern, os.X_OK) else "mris_thickness",
                         group="freesurfer", bin_dir=freesurfer_home / "bin" if config.postprocess_freesurfer_home is not None else None,
                         notes="Current surface-only backend: modern metrics or the explicit older-FreeSurfer thickness fallback.")

        if target == "tractography" and config.tractography_backend in {"csd_act", "saf"}:
            _add_core_python(specs, target)
            _add_mrtrix_commands(
                specs,
                target,
                ("mrconvert", "dwi2response", "dwi2fod", "mtnormalise", "tckgen", "tcksift2",
                 "5ttcheck", "5tt2gmwmi"),  # LE-9
                config.mrtrix_bin_dir,
            )

        if target == 'tractography' and config.tractography_backend == 'ukf':
            from tractography.ukf import resolve_executable
            _add_core_python(specs, target)
            for name, package in (('nrrd', 'pynrrd'), ('vtk', 'vtk')):
                _python(specs, target=target, import_name=name, package=package)
            try:
                binary = resolve_executable(config.ukf_executable, name='UKFTractography')
            except (OSError, RuntimeError):
                binary = None
            _command(specs, target=target, command='UKFTractography', group='ukf',
                     bin_dir=binary.parent if binary else None,
                     notes='Optional standalone UKFTractography CLI binary.')

        if target == "bundles":
            from tractography.wmql import WMQL_PYTHON_ENV_VARS

            _add_core_python(specs, target)
            wmql_python = _resolve_interpreter(config.wmql_python_executable)
            wmql_python_source = "user setting"
            if wmql_python is None:
                wmql_python, wmql_python_source = _env_path_with_source(*WMQL_PYTHON_ENV_VARS, resolve=False)
            if wmql_python is not None:
                _path(specs, target=target, key="wmql_python", label="WMQL Python executable",
                      path=wmql_python, path_kind="file", group="wmql", discovery_source=wmql_python_source)
                from shared.backend_sources import SOURCES

                for name, requirement in zip(("numpy", "nibabel", "vtk"), SOURCES["wmql"]["requirements"]):
                    _python(specs, target=target, import_name=name, package=requirement,
                            python_executable=wmql_python, key=f"python:wmql:{name}", label=f"{name} (WMQL)")

            tract_querier_root_source = "user setting"
            tract_querier_root = _resolve_path(config.tract_querier_root)
            if tract_querier_root is None:
                tract_querier_root, tract_querier_root_source = _env_path_with_source(
                    "SLICERDSPACE_TRACT_QUERIER_ROOT",
                    "TRACT_QUERIER_ROOT",
                )
            if tract_querier_root is None:
                tract_querier_root, _ = _first_existing_path(
                    (*_repo_checkout_roots(config.repo_root, "tract_querier"), *_common_checkout_roots("tract_querier", platform_name)),
                    kind="dir",
                )
                if tract_querier_root is not None:
                    tract_querier_root_source = "common path"
            if tract_querier_root is not None:
                _path(
                    specs,
                    target=target,
                    key="tract_querier_root",
                    label="Tract Querier checkout",
                    path=tract_querier_root,
                    path_kind="dir",
                    group="wmql",
                    discovery_source=tract_querier_root_source,
                )
                _path(
                    specs,
                    target=target,
                    key="tract_querier_root_script",
                    label="Tract Querier root CLI script",
                    path=tract_querier_root / "scripts" / "cli_tract_querier.py",
                    path_kind="file",
                    group="wmql",
                    discovery_source=tract_querier_root_source,
                )
                _python(
                    specs,
                    target=target,
                    import_name="tract_querier",
                    package="tract_querier",
                    install_requirement=_python_install_requirement_for_import("tract_querier"),
                    python_executable=wmql_python,
                    python_path_entries=(tract_querier_root,),
                    notes="Checked by adding the configured Tract Querier checkout to PYTHONPATH.",
                )
            else:
                _python(
                    specs,
                    target=target,
                    import_name="tract_querier",
                    package="tract_querier",
                    install_requirement=_python_install_requirement_for_import("tract_querier"),
                    python_executable=wmql_python,
                )

        if target == "connectome":
            _add_core_python(specs, target)
            # auto needs MRtrix3 for a .tck source (csd_act, saf); python never does.
            if config.connectome_backend == "mrtrix" or (
                    config.connectome_backend == "auto" and config.tractography_backend in ("csd_act", "saf")):
                _add_mrtrix_commands(specs, target, ("tck2connectome",), config.mrtrix_bin_dir)

        if target == "saf":
            _add_core_python(specs, target)
            for import_name, package in (("scipy", "scipy"), ("sklearn", "scikit-learn")):
                _python(specs, target=target, import_name=import_name, package=package)
            _add_mrtrix_commands(specs, target, ("tckgen", "tckstats", "tckconvert"), config.mrtrix_bin_dir)

        if target == "wma":
            from tractography.wma import resolve_configured_wma_root, resolve_wma_execution_backend

            wma_root_source = "user setting"
            wma_root = _resolve_path(config.wma_root)
            if wma_root is None:
                wma_root, wma_root_source = _env_path_with_source("SLICERDSPACE_WMA_ROOT", "WMA_ROOT")
            native_wma = resolve_wma_execution_backend(
                wma_root, atlas_family=config.wma_atlas,
                export_diffusion_measures=config.wma_export_diffusion_measures, platform=platform_name,
            ) == "native"
            if wma_root is None and native_wma:
                from shared.backend_sources import profile_path
                try:
                    wma_root = resolve_configured_wma_root(execution_backend="native", platform=platform_name)
                    wma_root_source = "discovered native WMA source"
                except FileNotFoundError:
                    wma_root = profile_path("wma")
                    wma_root_source = "managed source cache"
            if wma_root is None:
                wma_root, _ = _first_existing_path(
                    (*_repo_checkout_roots(config.repo_root, "wma"), *_common_checkout_roots("wma", platform_name)),
                    kind="dir",
                )
                if wma_root is not None:
                    wma_root_source = "common path"
            _add_core_python(specs, target)
            _python(specs, target=target, import_name="vtk", package="vtk",
                    notes="Required by WMA to read, harden, and write VTK/VTP bundle geometry.")
            _python(specs, target=target, import_name="SimpleITK", package="SimpleITK>=2.2.0",
                    notes="Required for pure-Python WMA transform hardening.")
            wma_packages = (("joblib", "joblib"), ("scipy", "scipy"), ("xlrd", "xlrd"),
                            ("matplotlib", "matplotlib"), ("pandas", "pandas"),
                            ("PIL", "Pillow"), ("statsmodels", "statsmodels"),
                            ("numpy", "numpy"), ("nibabel", "nibabel"))
            for import_name, package in wma_packages:
                _python(specs, target=target, import_name=import_name, package=package,
                        key=f"python:wma:{import_name}",
                        label=f"{import_name} (WMA)",
                        notes="Imported by the WhiteMatterAnalysis package.")
            _command(
                specs,
                target=target,
                command="tckconvert",
                group="mrtrix",
                bin_dir=config.mrtrix_bin_dir,
                required=False,
                notes="Required only when the WMA input tractogram is a TCK file.",
            )
            _env(
                specs,
                target=target,
                key="wma_root",
                label="WhiteMatterAnalysis checkout",
                env_vars=("SLICERDSPACE_WMA_ROOT", "WMA_ROOT"),
                group="wma",
                required=False,
                notes=("Prepare the pinned native source or supply it with --wma-root." if native_wma
                       else "Can also be supplied with --wma-root or by putting wm_apply_ORG_atlas_to_subject.sh on PATH."),
                resolved_path=wma_root,
                discovery_source=wma_root_source if wma_root is not None else "",
            )
            if wma_root is not None:
                _path(
                    specs,
                    target=target,
                    key="wma_root_path",
                    label="Native WhiteMatterAnalysis source" if native_wma else "WhiteMatterAnalysis checkout path",
                    path=wma_root,
                    path_kind="wma_native_source" if native_wma else "dir",
                    group="wma",
                    discovery_source=wma_root_source,
                )
            if not native_wma:
                _command(
                    specs,
                    target=target,
                    command="wm_apply_ORG_atlas_to_subject.sh",
                    group="wma",
                    bin_dir=wma_root / "bin" if config.wma_root is not None and wma_root is not None else None,
                )
                if platform_name == "Windows" and config.wma_atlas != "org" and wma_root is not None:
                    _path(specs, target=target, key="wma_atlas_python_bridge",
                          label="WMA atlas Python bridge (repair Windows runtime if missing)",
                          path=wma_root / "bin/python.exe", path_kind="file", group="wma",
                          discovery_source="managed Windows runtime")
            wma_atlas_dir_source = "user setting"
            wma_atlas_dir = _resolve_path(config.wma_atlas_dir)
            if wma_atlas_dir is None:
                atlas_env = ("SLICERDSPACE_WMA_ATLAS_" + config.wma_atlas.upper().replace("-", "_") + "_DIR",)
                if config.wma_atlas == "org":
                    atlas_env += ("SLICERDSPACE_WMA_ATLAS_DIR", "WMA_ATLAS_DIR")
                wma_atlas_dir, wma_atlas_dir_source = _env_path_with_source(
                    *atlas_env,
                )
            if wma_atlas_dir is None:
                from shared.optional_assets import resolve_wma_atlas_directory
                wma_atlas_dir = resolve_wma_atlas_directory(asset_root=config.model_assets_dir, atlas_family=config.wma_atlas)
                wma_atlas_dir_source = "verified shared resource directory"
            if wma_atlas_dir is None and config.wma_atlas == "org":
                wma_atlas_dir, _ = _first_existing_path(_common_wma_atlas_dirs(platform_name), kind="dir")
                if wma_atlas_dir is not None:
                    wma_atlas_dir_source = "common path"
            if wma_atlas_dir is not None:
                _path(
                    specs,
                    target=target,
                    key="wma_org_atlas",
                    label="WMA " + config.wma_atlas + " atlas directory",
                    path=wma_atlas_dir,
                    path_kind="dir",
                    group="wma",
                    discovery_source=wma_atlas_dir_source,
                )
                from tractography.wma_atlases import atlas_definition
                for child in atlas_definition(config.wma_atlas)["directories"]:
                    _path(
                        specs,
                        target=target,
                        key=f"wma_org_atlas_{child}",
                        label=f"WMA atlas subdirectory {child}",
                        path=wma_atlas_dir / child,
                        path_kind="dir",
                        group="wma",
                        discovery_source=wma_atlas_dir_source,
                    )
            else:
                _setting(
                    specs,
                    target=target,
                    key="wma_org_atlas",
                    label="WMA " + config.wma_atlas + " atlas directory",
                    group="wma",
                    notes="Selected atlas: " + config.wma_atlas + ". Prepare its resource profile or pass --wma-atlas-dir.",
                )
            fiber_cli_source = "user setting"
            fiber_cli = _resolve_path(config.fiber_tract_measurements_cli)
            if fiber_cli is None:
                fiber_cli, fiber_cli_source = _env_path_with_source(
                    "SLICERDSPACE_FIBER_TRACT_MEASUREMENTS_CLI",
                )
            if fiber_cli is not None:
                _path(
                    specs,
                    target=target,
                    key="fiber_tract_measurements_cli",
                    label="SlicerDMRI FiberTractMeasurements CLI",
                    path=fiber_cli,
                    path_kind="file",
                    group="slicer-dmri",
                    required=config.wma_export_diffusion_measures,
                    discovery_source=fiber_cli_source,
                )
            elif config.wma_export_diffusion_measures:
                _setting(specs, target=target, key="fiber_tract_measurements_cli",
                         label="SlicerDMRI FiberTractMeasurements CLI", group="slicer-dmri",
                         notes="Select the FiberTractMeasurements CLI for WMA diffusion measurements.")

        if target == "tractcloud":
            _add_core_python(specs, target)
            _python(specs, target=target, import_name="vtk", package="vtk",
                    notes="Required by the pipeline host to decode bundle geometry; bundled with Slicer.")
            tractcloud_root_source = "user setting"
            tractcloud_root = _resolve_path(config.tractcloud_root)
            if tractcloud_root is None:
                tractcloud_root, tractcloud_root_source = _env_path_with_source(
                    "SLICERDSPACE_TRACTCLOUD_ROOT",
                    "TRACTCLOUD_ROOT",
                )
            if tractcloud_root is None:
                tractcloud_root, _ = _first_existing_path(
                    (*_repo_checkout_roots(config.repo_root, "tractcloud"), *_common_checkout_roots("tractcloud", platform_name)),
                    kind="dir",
                )
                if tractcloud_root is not None:
                    tractcloud_root_source = "common path"
            tractcloud_python_source = "user setting"
            tractcloud_python = _resolve_interpreter(config.tractcloud_python_executable)
            if tractcloud_python is None:
                tractcloud_python, tractcloud_python_source = _env_path_with_source(
                    "SLICERDSPACE_TRACTCLOUD_PYTHON_EXECUTABLE",
                    "TRACTCLOUD_PYTHON_EXECUTABLE",
                    resolve=False,
                )
            auto_darwin_tractcloud_python = False
            if tractcloud_python is None and platform_name == "Darwin":
                from shared.backend_sources import default_darwin_arm64_tractcloud_python, needs_darwin_arm64_tractcloud_python
                if needs_darwin_arm64_tractcloud_python():
                    tractcloud_python = default_darwin_arm64_tractcloud_python()
                    tractcloud_python_source = "Apple Silicon native arm64 venv"
                    auto_darwin_tractcloud_python = True
            if tractcloud_python is not None and (not auto_darwin_tractcloud_python or tractcloud_python.is_file()):
                _path(
                    specs,
                    target=target,
                    key="tractcloud_python",
                    label="TractCloud Python executable",
                    path=tractcloud_python,
                    path_kind="file",
                    group="tractcloud",
                    discovery_source=tractcloud_python_source,
                )
            _env(
                specs,
                target=target,
                key="tractcloud_root",
                label="TractCloud checkout/package",
                env_vars=("SLICERDSPACE_TRACTCLOUD_ROOT", "TRACTCLOUD_ROOT"),
                group="tractcloud",
                required=False,
                notes="Can also be supplied with --tractcloud-root.",
                resolved_path=tractcloud_root,
                discovery_source=tractcloud_root_source if tractcloud_root is not None else "",
            )
            if tractcloud_root is not None:
                _path(
                    specs,
                    target=target,
                    key="tractcloud_root_path",
                    label="TractCloud checkout path",
                    path=tractcloud_root,
                    path_kind="dir",
                    group="tractcloud",
                    discovery_source=tractcloud_root_source,
                )
                python_path_entries = (_tractcloud_pythonpath(tractcloud_root),)
            else:
                python_path_entries = ()
            for import_name, package in (('numpy', 'numpy>=1.21'), ('vtk', 'vtk>=9')):
                _python(specs, target=target, import_name=import_name, package=package,
                        python_executable=tractcloud_python, key='python:tractcloud:' + import_name,
                        label=import_name + ' (TractCloud)')
            _python(
                specs,
                target=target,
                import_name="tractcloud",
                package="tractcloud",
                python_executable=tractcloud_python,
                python_path_entries=python_path_entries,
            )
            # Slicer 5.6 (Python 3.9) and macOS x86_64 Slicer 5.10 (Python 3.12)
            # use torch 2.2.2, which supports torch.load(..., weights_only=True).
            _python(
                specs,
                target=target,
                import_name="torch",
                package="torch>=2.0.0" if (sys.version_info < (3, 10) or platform_name == "Darwin") else "torch>=2.3.1",
                python_executable=tractcloud_python,
                key='python:tractcloud:torch',
                notes="Inside Slicer, prefer installing torch via the Slicer PyTorch extension.",
            )
            _device(
                specs,
                target=target,
                device=config.tractcloud_device,
                python_executable=tractcloud_python or config.python_executable,
            )
            tractcloud_data_dir_source = "user setting"
            tractcloud_data_dir = _resolve_path(config.tractcloud_data_dir)
            if tractcloud_data_dir is None:
                tractcloud_data_dir, tractcloud_data_dir_source = _env_path_with_source(
                    "SLICERDSPACE_TRACTCLOUD_DATA_DIR",
                    "TRACTCLOUD_DATA_DIR",
                )
            if tractcloud_data_dir is None:
                from shared.optional_assets import verified_resource_directory
                tractcloud_data_dir = verified_resource_directory(
                    "tractcloud", asset_root=config.model_assets_dir, bundled_fallback=True)
                tractcloud_data_dir_source = "verified shared resource directory"
            if tractcloud_data_dir is not None:
                _path(
                    specs,
                    target=target,
                    key="tractcloud_data_dir",
                    label="TractCloud model/data directory",
                    path=tractcloud_data_dir,
                    path_kind="dir",
                    group="tractcloud",
                    discovery_source=tractcloud_data_dir_source,
                )
                for relative in ("TrainedModel/best_tract_f1_model.pth", "TrainedModel/cli_args.txt",
                                 "TrainData_800clu800ol/HCP_mass_center.npy"):
                    _path(specs, target=target, key="tractcloud_data:" + relative,
                          label="TractCloud " + relative, path=tractcloud_data_dir / relative,
                          path_kind="file", group="tractcloud", discovery_source=tractcloud_data_dir_source)
            else:
                _setting(specs, target=target, key="tractcloud_data_dir", label="TractCloud inference resources",
                         group="tractcloud", notes="Prepare the selected environment to download verified inference resources, or configure an existing TractCloud data directory.")

    return tuple(
        sorted(
            _apply_default_python(
                specs.values(),
                resolve_config_python_executable(config),
                config.python_path_entries,
            ),
            key=lambda item: item.key,
        )
    )


def _install_hint(spec: DependencySpec, platform_name: str) -> str:
    if spec.kind == "python" and spec.python_package:
        python_bin = spec.python_executable.as_posix() if spec.python_executable else "python"
        requirement = spec.python_install_requirement or spec.python_package
        return f"Install in the checked Python/Slicer Python: {python_bin} -m pip install '{requirement}'"
    if spec.kind == "setting":
        return spec.notes or "Provide the required CLI/GUI setting before running this target."
    if spec.install_group == "mrtrix":
        if platform_name == "Darwin":
            return "Install MRtrix3, for example: brew install mrtrix3, or use a conda environment."
        if platform_name == "Windows":
            return "Use WSL2/Linux or a conda/container backend for MRtrix3; native Windows support is not recommended."
        return "Install MRtrix3 and add its bin directory to PATH, or pass --mrtrix-bin-dir."
    if spec.install_group == "fsl":
        return "Install FSL/eddy/topup via the official FSL installer, then add $FSLDIR/bin to PATH or pass --preprocessing-fsl-bin-dir."
    if spec.install_group == "freesurfer":
        return "Install FreeSurfer, set FREESURFER_HOME, source SetUpFreeSurfer.sh, and provide a FreeSurfer license."
    if spec.path_kind == "wma_native_source":
        return "Prepare the pinned WhiteMatterAnalysis source or select its native Python checkout with --wma-root."
    if spec.install_group == "wma":
        return "Install/configure external WhiteMatterAnalysis and ORG atlas; pass --wma-root/--wma-atlas-dir or set DSPACE_WMA_ROOT."
    if spec.install_group == "tractcloud":
        return "Install/configure external TractCloud package/check-out and model data; pass --tractcloud-root/--tractcloud-data-dir."
    if spec.install_group == "model-resources":
        from shared.model_assets import OTHER_RELEASE_MARKER

        if "is incomplete" in spec.notes or OTHER_RELEASE_MARKER in spec.notes:
            # LE-2: names the missing files and the 'Install models' action. A bundled copy of another model
            # release names the download: the generic hint below names "--profile core", which holds no surface
            # file. The Markdown notes report shows only this hint; the panel card shows the notes.
            return spec.notes
        return "Run scripts/download_model_assets.py --profile core --asset-root <path>."
    if spec.install_group == 'ukf':
        return 'Install standalone UKFTractography and add it to PATH, or pass --ukf-executable.'
    if spec.install_group == "device":
        hint = (
            "Use CPU, or ensure CUDA (NVIDIA) or Apple Silicon Metal (MPS) PyTorch acceleration "
            "is available in the selected Python/Slicer environment."
        )
        return hint + " " + WINDOWS_GPU_NOTE if platform_name == "Windows" else hint
    return spec.notes


def _parse_json_probe_output(stdout: str) -> dict[str, Any]:
    """Parse a JSON probe result even when a launcher prints startup notices."""

    stripped = stdout.strip()
    if not stripped:
        return {}
    try:
        payload = json.loads(stripped)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    for line in reversed(stripped.splitlines()):
        try:
            payload = json.loads(line.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ValueError(f"Python dependency probe did not emit a JSON object: {stripped!r}")


def _python_requirement_details(package: str, installed_version: Optional[str]) -> tuple[Optional[str], Optional[bool]]:
    """Return a package specifier and whether the installed release satisfies it."""

    if not package:
        return None, None
    try:
        from packaging.requirements import Requirement

        requirement = Requirement(package)
    except (ModuleNotFoundError, ValueError):
        return None, None
    specifier = str(requirement.specifier) or None
    if specifier is None or installed_version is None:
        return specifier, None
    return specifier, requirement.specifier.contains(installed_version, prereleases=True)


def _python_distribution_name(package: str) -> Optional[str]:
    if not package:
        return None
    try:
        from packaging.requirements import Requirement

        return Requirement(package).name
    except (ModuleNotFoundError, ValueError):
        return None


def _bundled_prepend_paths(python_path: Path) -> list[str]:
    del python_path
    return []


def _windows_dll_probe_snippet() -> str:
    if sys.platform != "win32":
        return ""
    return (
        "import os as _os, pathlib as _pl; _dll_h = []; "
        "_add_dll = getattr(_os, 'add_dll_directory', None)\n"
        "if callable(_add_dll):\n"
        "    for _sp in list(sys.path):\n"
        "        _p = _pl.Path(_sp)\n"
        "        for _rel in (('torch', 'lib'), ('pywin32_system32',)):\n"
        "            _d = _p.joinpath(*_rel)\n"
        "            if _d.is_dir():\n"
        "                try: _dll_h.append(_add_dll(str(_d)))\n"
        "                except OSError: pass\n"
        "        _nv = _p / 'nvidia'\n"
        "        if _nv.is_dir():\n"
        "            for _sub in _nv.iterdir():\n"
        "                for _leaf in ('bin', 'lib'):\n"
        "                    _d = _sub / _leaf\n"
        "                    if _d.is_dir():\n"
        "                        try: _dll_h.append(_add_dll(str(_d)))\n"
        "                        except OSError: pass\n"
        "    for _ek in ('CUDA_PATH', 'CUDA_HOME'):\n"
        "        _ev = _os.environ.get(_ek, '').strip()\n"
        "        if _ev and (_pl.Path(_ev) / 'bin').is_dir():\n"
        "            try: _dll_h.append(_add_dll(str(_pl.Path(_ev) / 'bin')))\n"
        "            except OSError: pass\n"
    )


def _python_probe_command(python_path: Path, probe: str) -> list[str]:
    return [python_path.as_posix(), "-c", probe]


def _check_cuda_device(
    device: str,
    python_executable: Optional[Path],
    python_path_entries: Iterable[Path] = (),
) -> tuple[bool, dict[str, Any]]:
    python_path = python_executable or Path(sys.executable)
    resolved_python_paths = tuple(path.expanduser().resolve() for path in python_path_entries if path)
    # Explicit caller python_path_entries MUST precede bundled site-packages so user/configured
    # CUDA torch installs are never shadowed by bundled CPU-only torch.
    prepend_paths = [*(path.as_posix() for path in resolved_python_paths), *_bundled_prepend_paths(python_path)]
    probe_cache = _ACTIVE_CUDA_PROBE_CACHE.get()
    cache_key = (
        "cuda_runtime_probe",
        python_path.as_posix(),
        tuple(path.as_posix() for path in resolved_python_paths),
        os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    if probe_cache is not None and cache_key in probe_cache:
        details = dict(probe_cache[cache_key])
    else:
        # Use ascii(prepend_paths) so non-ASCII Windows paths stay 7-bit ASCII across subprocess argv.
        probe = (
            "import json, sys; "
            f"sys.path[:0] = {ascii(prepend_paths)}; "
            "payload = {'torch_importable': False, 'cuda_available': False, 'device_count': 0, "
            "'mps_available': False, 'torch_version': None, 'torch_cuda_build': None, "
            "'per_device_ok': {}, 'usable_indices': [], 'per_device_error': {}, "
            "'per_device_name': {}, 'per_device_capability': {}, 'error': None}; "
            "\n" + _windows_dll_probe_snippet()
            + "try:\n"
            "    import torch\n"
            "    payload['torch_importable'] = True\n"
            "    payload['torch_version'] = getattr(torch, '__version__', None)\n"
            "    payload['torch_cuda_build'] = getattr(getattr(torch, 'version', None), 'cuda', None)\n"
            "    raw_cuda = bool(torch.cuda.is_available())\n"
            "    count = int(torch.cuda.device_count()) if raw_cuda else 0\n"
            "    payload['device_count'] = count\n"
            "    if raw_cuda and count > 0:\n"
            "        for _idx in range(count):\n"
            "            _k = str(_idx)\n"
            "            try:\n"
            "                payload['per_device_name'][_k] = torch.cuda.get_device_name(_idx)\n"
            "                payload['per_device_capability'][_k] = list(torch.cuda.get_device_capability(_idx))\n"
            "            except Exception:\n"
            "                pass\n"
            "            try:\n"
            "                _t = torch.zeros(1, device=f'cuda:{_idx}') + 1\n"
            "                _sync = getattr(torch.cuda, 'synchronize', None)\n"
            "                if callable(_sync):\n"
            "                    try:\n"
            "                        _sync(_idx)\n"
            "                    except TypeError:\n"
            "                        _sync()\n"
            "                _ok = bool(_t.item() == 1.0)\n"
            "                payload['per_device_ok'][_k] = _ok\n"
            "                if _ok:\n"
            "                    payload['usable_indices'].append(_idx)\n"
            "                else:\n"
            "                    payload['per_device_error'][_k] = f'CUDA kernel returned unexpected value on cuda:{_idx}'\n"
            "            except Exception as cuda_exc:\n"
            "                payload['per_device_ok'][_k] = False\n"
            "                payload['per_device_error'][_k] = str(cuda_exc)\n"
            "        payload['cuda_available'] = bool(payload['usable_indices'])\n"
            "        payload['cuda_kernel_ok'] = bool(payload['usable_indices'])\n"
            "        _primary = str(payload['usable_indices'][0]) if payload['usable_indices'] else '0'\n"
            "        if _primary in payload['per_device_name']:\n"
            "            payload['device_name'] = payload['per_device_name'][_primary]\n"
            "        if _primary in payload['per_device_capability']:\n"
            "            payload['compute_capability'] = payload['per_device_capability'][_primary]\n"
            "        if not payload['usable_indices'] and payload['per_device_error']:\n"
            "            payload['cuda_kernel_error'] = payload['per_device_error'].get('0') or next(iter(payload['per_device_error'].values()))\n"
            "    mps_mod = getattr(getattr(torch, 'backends', None), 'mps', None)\n"
            "    mps_fn = getattr(mps_mod, 'is_available', None)\n"
            "    payload['mps_available'] = bool(callable(mps_fn) and mps_fn() is True)\n"
            "except Exception as exc:\n"
            "    payload['error'] = str(exc)\n"
            "print(json.dumps(payload))"
        )
        try:
            completed = subprocess.run(
                _python_probe_command(python_path, probe),
                check=True,
                capture_output=True,
                timeout=DEPENDENCY_PROBE_TIMEOUT_SECONDS,
                env=python_tool_environment(python_path),
                **subprocess_no_window_kwargs(**text_subprocess_kwargs()),
            )
            details = _parse_json_probe_output(completed.stdout)
        except subprocess.TimeoutExpired as exc:
            details = {
                "torch_importable": False,
                "cuda_available": False,
                "device_count": 0,
                "mps_available": False,
                "torch_version": None,
                "torch_cuda_build": None,
                "error": _probe_timeout_error(exc),
            }
        except Exception as exc:
            details = {
                "torch_importable": False,
                "cuda_available": False,
                "device_count": 0,
                "mps_available": False,
                "torch_version": None,
                "torch_cuda_build": None,
                "error": str(exc),
            }
        if probe_cache is not None:
            probe_cache[cache_key] = dict(details)

    requested_index: Optional[int] = None
    if ":" in device:
        try:
            requested_index = int(device.split(":", 1)[1])
        except ValueError:
            requested_index = None

    device_count = int(details.get("device_count") or 0)
    per_device_ok = details.get("per_device_ok")
    per_device_error = details.get("per_device_error") if isinstance(details.get("per_device_error"), dict) else {}
    usable_indices = details.get("usable_indices")

    if isinstance(per_device_ok, dict) and per_device_ok:
        if requested_index is not None:
            if requested_index < 0 or requested_index >= device_count:
                available = False
                details["cuda_kernel_ok"] = False
            else:
                k = str(requested_index)
                available = bool(per_device_ok.get(k, False))
                details["cuda_kernel_ok"] = available
                per_names = details.get("per_device_name") if isinstance(details.get("per_device_name"), dict) else {}
                per_caps = details.get("per_device_capability") if isinstance(details.get("per_device_capability"), dict) else {}
                if k in per_names:
                    details["device_name"] = per_names[k]
                if k in per_caps:
                    details["compute_capability"] = per_caps[k]
                if not available and k in per_device_error:
                    details["cuda_kernel_error"] = per_device_error[k]
                elif available:
                    details.pop("cuda_kernel_error", None)
        else:
            available = bool(usable_indices) if isinstance(usable_indices, list) else any(per_device_ok.values())
    else:
        available = bool(details.get("cuda_available"))
        if requested_index is not None:
            available = available and 0 <= requested_index < device_count

    details["requested_device"] = device
    details["requested_index"] = requested_index
    details["python_executable"] = python_path.as_posix()
    details["pythonpath"] = [path.as_posix() for path in resolved_python_paths]
    return available, details


def torch_numpy_abi_probe(
    python_executable: Optional[Path] = None,
    python_path_entries: Iterable[Path] = (),
) -> dict[str, Any]:
    """D4: run ``torch.from_numpy(numpy.zeros(1))`` in a short worker with the bundle activated like a pipeline worker.

    The GUI process always holds Slicer's NumPy, so the check never imports the bundled torch in process.
    Returns ``numpy_version``, ``torch_version``, ``ok`` (the array exchange worked), ``abi_mismatch`` and
    ``error``. A completed result is cached for the session; a timeout or a launch failure is not.
    """
    python_path = python_executable or Path(sys.executable)
    entries = tuple(path.expanduser().resolve() for path in python_path_entries if path)
    cache_key = (python_path.as_posix(), tuple(path.as_posix() for path in entries))
    cached = _TORCH_ABI_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)
    prepend_paths = [*(path.as_posix() for path in entries), *_bundled_prepend_paths(python_path)]
    probe = (
        "import json, sys\n"
        f"sys.path[:0] = {ascii(prepend_paths)}\n"
        + _windows_dll_probe_snippet()
        + "payload = {'numpy_version': None, 'torch_version': None, 'ok': False, 'abi_mismatch': False, 'error': None}\n"
        "try:\n"
        "    import numpy\n"
        "    payload['numpy_version'] = numpy.__version__\n"
        "except Exception as exc:\n"
        "    payload['error'] = 'NumPy: ' + str(exc)\n"
        "else:\n"
        "    try:\n"
        "        import torch\n"
        "        payload['torch_version'] = getattr(torch, '__version__', None)\n"
        "        torch.from_numpy(numpy.zeros(1))\n"
        "        payload['ok'] = True\n"
        "    except ImportError as exc:\n"
        "        payload['error'] = str(exc)\n"
        "        payload['abi_mismatch'] = 'numpy' in str(exc).lower() and payload['torch_version'] is None\n"
        "    except Exception as exc:\n"
        "        payload['error'] = str(exc)\n"
        "        payload['abi_mismatch'] = payload['torch_version'] is not None\n"
        "print(json.dumps(payload))\n"
    )
    try:
        completed = subprocess.run(
            _python_probe_command(python_path, probe),
            check=True,
            capture_output=True,
            timeout=TORCH_ABI_PROBE_TIMEOUT_SECONDS,
            env=python_tool_environment(python_path),
            **subprocess_no_window_kwargs(**text_subprocess_kwargs()),
        )
        details = _parse_json_probe_output(completed.stdout)
    except subprocess.TimeoutExpired as exc:
        return {"numpy_version": None, "torch_version": None, "ok": False, "abi_mismatch": False,
                "error": f"PyTorch check timed out after {exc.timeout:g}s"}
    except Exception as exc:
        return {"numpy_version": None, "torch_version": None, "ok": False, "abi_mismatch": False,
                "error": str(exc)}
    _TORCH_ABI_CACHE[cache_key] = dict(details)
    return dict(details)


def _bundle_runtime_numpy_floor() -> Optional[str]:
    return None


def _numpy_below_floor(version: Optional[str], floor: str) -> bool:
    try:
        from packaging.version import Version

        return bool(version) and Version(version) < Version(floor)
    except Exception:  # a missing packaging module or an unparsable version must not block the run
        return False


def _reason_and_fix(message: str) -> tuple[str, str]:
    """b2-os, decision 4: split "<reason>; <action>" into a reason sentence and a fix sentence (fix "" without one)."""
    reason, sep, action = (message or "").rpartition("; ")
    if not sep or not reason.strip() or not action.strip():
        return message, ""
    action = action.strip().rstrip(".")
    return reason.strip().rstrip(".") + ".", action[:1].upper() + action[1:] + "."


def _surface_runtime_hint(surface: dict[str, Any]) -> str:
    """b2-os, decisions 3 and 4: the fix of the surface runtime row; never the reason again.

    An OS-blocked runtime gives the hint of its state (upgrade, FreeSurfer home, untick; or the download). A record
    from an older inspector with ``macos_blocked`` and no hint is treated as remedy 'none'.
    """
    if surface.get('components_available'):
        return ''
    if surface.get('install_hint'):
        return str(surface['install_hint'])
    if surface.get('macos_blocked'):
        import re
        from shared.surface_runtime import os_block_texts
        found = re.search(r'macOS ([0-9.]+) or later \(this Mac: ([0-9.]+)\)', str(surface.get('notes') or ''))
        return os_block_texts(*found.groups())['hint'] if found else ''
    return ('Use Environment > Prepare for qualified precompiled components, or configure an existing runtime. If its '
            'archive is not yet published, import the verified offline bundle. Source compilation is an expert CLI '
            'opt-in; Check never installs.')


def _runtime_compatibility_statuses(
    specs: Iterable[DependencySpec],
    statuses: Iterable[DependencyStatus],
) -> tuple[DependencyStatus, ...]:
    """Check PyTorch / NumPy ABI interoperability when torch is available."""
    specs = tuple(specs)
    rows: list[DependencyStatus] = []
    available_torch = {item.key for item in statuses if item.kind == "python" and item.status == "available"}
    torch_specs = [spec for spec in specs if spec.kind == "python" and spec.python_import == "torch"
                   and spec.key in available_torch]
    groups: dict[tuple[Any, ...], list[DependencySpec]] = {}
    for spec in torch_specs:
        groups.setdefault((spec.python_executable, spec.python_path_entries), []).append(spec)
    for (python_executable, entries), group in groups.items():
        targets = tuple(dict.fromkeys(target for spec in group for target in spec.targets))
        probe = torch_numpy_abi_probe(python_executable, entries)
        if probe.get("abi_mismatch"):
            numpy_version = probe.get("numpy_version") or "unknown"
            message = f"PyTorch cannot exchange arrays with NumPy {numpy_version} in this Slicer."
            rows.append(DependencyStatus(
                key="torch_numpy_abi", kind="setting", label="PyTorch and NumPy compatibility",
                status="missing", required=True, targets=targets,
                details={"notes": message, "error": probe.get("error"), "numpy_version": numpy_version,
                         "torch_version": probe.get("torch_version"), "detected_source": "torch.from_numpy probe"},
                install_hint="Reinstall the SlicerDSpace package for this Slicer.",
                install_group="slicerdspace-package",
            ))
        floor = _bundle_runtime_numpy_floor()
        if floor and _numpy_below_floor(probe.get("numpy_version"), floor):
            message = (f"Slicer's NumPy {probe['numpy_version']} is older than the NumPy {floor} that the bundled "
                       "packages need.")
            rows.append(DependencyStatus(
                key="slicer_numpy_floor", kind="setting", label="Slicer NumPy version",
                status="missing", required=True, targets=targets,
                details={"notes": message, "numpy_version": probe["numpy_version"], "numpy_minimum": floor,
                         "detected_source": "python-runtime.json"},
                install_hint=f"Use a Slicer release that ships NumPy {floor} or newer.",
                install_group="slicerdspace-package",
            ))
    return tuple(rows)


LINUX_GLIBC_FLOOR = (2, 34)
LINUX_GLIBC_FLOOR_TEXT = "2.34"
LINUX_GLIBC_SUPPORTED_SYSTEMS = "Ubuntu 22.04+, Debian 12+, RHEL/Rocky/Alma 9+"
LINUX_GLIBC_AFFECTED = ("bundled MRtrix mrcrop", "the FreeSurfer surface tools of the surface runtime")


def linux_glibc_version_with_source() -> tuple[Optional[tuple[int, ...]], str]:
    """G1/O-P2-3: the host glibc version and the source that gave it ("" when it cannot be read: musl, non-Linux)."""
    import re

    candidates = []
    try:
        candidates.append(("os.confstr CS_GNU_LIBC_VERSION", os.confstr("CS_GNU_LIBC_VERSION") or ""))
    except (AttributeError, OSError, ValueError):
        pass
    try:
        name, version = platform.libc_ver()
        if name == "glibc":
            candidates.append(("platform.libc_ver", f"glibc {version}"))
    except Exception:
        pass
    for source, text in candidates:
        match = re.search(r"glibc\s+(\d+)\.(\d+)", text)
        if match:
            return (int(match.group(1)), int(match.group(2))), source
    return None, ""


def linux_glibc_version() -> Optional[tuple[int, ...]]:
    """G1: the host glibc version as an integer tuple, or None when it cannot be read (musl, non-Linux)."""
    return linux_glibc_version_with_source()[0]


def _linux_glibc_floor_statuses(
    specs: Iterable[DependencySpec],
    statuses: Iterable[DependencyStatus],
    *,
    glibc: Optional[tuple[int, ...]] = None,
    host_platform: Optional[str] = None,
) -> tuple[DependencyStatus, ...]:
    """G1: a non-blocking row. Bundled MRtrix mrcrop and the surface-runtime FreeSurfer tools need glibc 2.34."""
    if (host_platform if host_platform is not None else (platform.system() or "")) != "Linux":
        return ()
    groups = {"mrtrix", "surface-runtime"}
    targets = tuple(dict.fromkeys(
        [t for spec in specs if spec.install_group in groups for t in spec.targets]
        + [t for item in statuses if item.install_group in groups for t in item.targets]
    ))
    if not targets:
        return ()
    if glibc is not None:
        found, source = glibc, "value passed by the caller"
    else:
        found, source = linux_glibc_version_with_source()
        source = source or "unavailable (no glibc version could be read)"
    below = found is not None and tuple(found) < LINUX_GLIBC_FLOOR
    found_text = ".".join(str(part) for part in found) if found else "unknown"
    message = fix = ""
    if below:
        message = (f"This Linux has glibc {found_text}; the bundled MRtrix mrcrop and the FreeSurfer surface tools of the "
                   f"surface runtime need glibc {LINUX_GLIBC_FLOOR_TEXT} or newer and will fail. Other steps, such as DTI, still run.")
        fix = (f"Use a Linux with glibc {LINUX_GLIBC_FLOOR_TEXT} or newer. "
               f"Supported systems: {LINUX_GLIBC_SUPPORTED_SYSTEMS}.")
    return (DependencyStatus(
        key="linux_glibc_floor", kind="setting", label="Linux glibc version",
        status="missing" if below else "available", required=False, targets=targets,
        details={"notes": message, "glibc_version": found_text, "glibc_minimum": LINUX_GLIBC_FLOOR_TEXT,
                 "affected": list(LINUX_GLIBC_AFFECTED), "detected_source": source},
        install_hint=fix, install_group="",
    ),)


def _check_mps_device(
    python_executable: Optional[Path],
    python_path_entries: Iterable[Path] = (),
) -> tuple[bool, dict[str, Any]]:
    _, details = _check_cuda_device("mps", python_executable, python_path_entries)
    available = bool(details.get("mps_available") is True)
    details["requested_device"] = "mps"
    details["requested_index"] = None
    return available, details


def resolve_auto_torch_device(
    device: str = "auto",
    python_executable: Optional[Path] = None,
    python_path_entries: Iterable[Path] = (),
) -> str:
    """Resolve ``auto`` to one concrete torch device without running both CPU and GPU paths."""
    import time

    normalized = (device or "auto").strip().lower()
    if normalized in {"", "auto"}:
        available, details = _check_cuda_device("cuda:0", python_executable, python_path_entries)
        if details.get("error"):
            raise RuntimeError("Cannot determine PyTorch GPU availability in the selected runtime: " + str(details["error"]) +
                               ". Fix that runtime or explicitly choose CPU; no silent CPU fallback.")
        usable = details.get("usable_indices")
        resolved = "cpu"
        if isinstance(usable, list):
            if usable:
                resolved = f"cuda:{int(usable[0])}"
            elif details.get("mps_available") is True:
                resolved = "mps"
        elif available and int(details.get("device_count") or 0) > 0:
            resolved = "cuda:0"
        elif details.get("mps_available") is True:
            resolved = "mps"
        if not tuple(python_path_entries):
            python_path = python_executable or Path(sys.executable)
            _AUTO_TORCH_DEVICE_CACHE[(python_path.as_posix(), os.environ.get("CUDA_VISIBLE_DEVICES"))] = (
                time.monotonic(),
                resolved,
            )
        return resolved
    if normalized == "cuda":
        return "cuda:0"
    if normalized in {"mps", "mps:0"}:
        return "mps"
    return normalized


SURFACE_MIN_FREE_GPU_GIB = 7.0  # LE-3 / CUDA-7: matches ddsurfer_backend predict.py lazy single-surface CUDA minimum (5.5 + 1.5 GiB)
_CUDA_FREE_CACHE: dict[tuple[Any, ...], tuple[float, Optional[float]]] = {}
_AUTO_TORCH_DEVICE_CACHE: dict[tuple[Any, ...], tuple[float, str]] = {}
_CUDA_FREE_CACHE_SECONDS = 60.0


def _global_vram_cap_gib() -> Optional[float]:
    """Read optional global VRAM cap in GiB from ``SLICERDSPACE_MAX_VRAM_GIB`` (or alias ``SLICERDSPACE_MAX_VRAM_GB``)."""
    for env_name in ("SLICERDSPACE_MAX_VRAM_GIB", "SLICERDSPACE_MAX_VRAM_GB"):
        raw = os.environ.get(env_name, "").strip()
        if not raw:
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        if math.isfinite(val) and val > 0.0:
            return val
    return None


def _clamp_cuda_free_gib(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    cap = _global_vram_cap_gib()
    if cap is not None:
        return min(float(value), cap)
    return float(value)


def effective_surface_max_gpu_gib(configured_max_gpu_gib: float) -> float:
    """Clamp DDSurfer's ``--max-gpu-gib`` budget to the global VRAM cap when configured."""
    value = float(configured_max_gpu_gib)
    cap = _global_vram_cap_gib()
    if cap is not None:
        return min(value, cap)
    return value


def cuda_free_gib(
    device: str = "cuda:0", python_executable: Optional[Path] = None, *, cached_only: bool = False
) -> Optional[float]:
    """LE-3: free GPU memory in GiB from ``torch.cuda.mem_get_info`` in the selected runtime, or None if unknown.

    Honors any global VRAM cap (``SLICERDSPACE_MAX_VRAM_GIB``) by clamping the effective budget to
    ``min(free_gib, cap_gib)``. The torch import runs in a child process (the selected interpreter may not be
    this one) and the raw probe answer is cached for one minute, so a plan and the run that follows it ask the
    GPU once. ``cached_only`` (plan time, GUI thread) never starts the probe: it returns the cached value or None.
    """

    import time

    python_path = python_executable or Path(sys.executable)
    key = (python_path.as_posix(), device, os.environ.get("CUDA_VISIBLE_DEVICES"))
    now = time.monotonic()
    cached = _CUDA_FREE_CACHE.get(key)
    if cached is not None and now - cached[0] < _CUDA_FREE_CACHE_SECONDS:
        return _clamp_cuda_free_gib(cached[1])
    if cached_only:
        return None
    index = 0
    if ":" in device:
        try:
            index = int(device.split(":", 1)[1])
        except ValueError:
            index = 0
    probe = (
        "import json, sys; "
        f"sys.path[:0] = {ascii(_bundled_prepend_paths(python_path))}; "
        "\n" + _windows_dll_probe_snippet()
        + "try:\n"
        "    import torch\n"
        f"    free, total = torch.cuda.mem_get_info({index})\n"
        "    if isinstance(total, (int, float)) and total > 0:\n"
        "        free = min(free, total)\n"
        "    print(json.dumps({'free_gib': free / 1024**3}))\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'free_gib': None, 'error': str(exc)}))\n"
    )
    value: Optional[float] = None
    try:
        completed = subprocess.run(
            _python_probe_command(python_path, probe),
            check=True,
            capture_output=True,
            timeout=DEPENDENCY_PROBE_TIMEOUT_SECONDS,
            env=python_tool_environment(python_path),
            **subprocess_no_window_kwargs(**text_subprocess_kwargs()),
        )
        payload = _parse_json_probe_output(completed.stdout)
        raw = payload.get("free_gib") if isinstance(payload, dict) else None
        value = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else None
    except Exception:
        value = None
    _CUDA_FREE_CACHE[key] = (now, value)
    return _clamp_cuda_free_gib(value)


def _is_macos() -> bool:
    return sys.platform == "darwin"


def _resolve_surface_auto_cuda_device(
    python_executable: Optional[Path] = None,
    *,
    cached_only: bool = False,
) -> str:
    """Resolve the concrete CUDA device selected by ``auto`` for DDSurfer VRAM preflight."""
    import time

    python_path = python_executable or Path(sys.executable)
    key = (python_path.as_posix(), os.environ.get("CUDA_VISIBLE_DEVICES"))
    now = time.monotonic()
    if cached_only:
        cached = _AUTO_TORCH_DEVICE_CACHE.get(key)
        if cached is not None and now - cached[0] < _CUDA_FREE_CACHE_SECONDS:
            target = str(cached[1] or "").strip().lower()
            if target == "cuda":
                return "cuda:0"
            if target.startswith("cuda:"):
                return target
        return "cuda:0"
    try:
        resolved = str(resolve_auto_torch_device("auto", python_executable) or "").strip().lower()
    except Exception:
        return "cuda:0"
    if resolved == "cuda":
        resolved = "cuda:0"
    if resolved.startswith("cuda:"):
        _AUTO_TORCH_DEVICE_CACHE[key] = (now, resolved)
        return resolved
    # When auto does not resolve to CUDA (e.g. CPU-only host or a unit test patching only cuda_free_gib),
    # probe cuda:0 (which returns None -> "ok" on real CPU-only hosts and honors cuda_free_gib mocks).
    return "cuda:0"


def surface_gpu_memory_decision(
    device: str,
    python_executable: Optional[Path] = None,
    *,
    cached_only: bool = False,
    resolved_device: Optional[str] = None,
) -> tuple[str, str]:
    """LE-3: decide before the run whether DDSurfer has the GPU memory it needs.

    Returns ``("ok", "")``, ``("cpu", note)`` (device ``auto`` with too little free GPU memory: run the surface
    stage on CPU) or ``("block", reason)`` (an explicit CUDA device with too little free memory).
    Anything unknown (no CUDA, probe failed) returns ``ok``: predict.py keeps its own check at run time.
    """

    normalized = (device or "auto").strip().lower()
    explicit = normalized == "cuda" or normalized.startswith("cuda:")
    if normalized in {"", "auto"}:
        if _is_macos():
            return "ok", ""  # no CUDA on macOS
        target_dev = str(resolved_device or "").strip().lower()
        if not target_dev:
            target_dev = _resolve_surface_auto_cuda_device(python_executable, cached_only=cached_only)
        if target_dev == "cuda":
            target_dev = "cuda:0"
        if not target_dev.startswith("cuda:"):
            return "ok", ""
        normalized = target_dev
    elif not explicit:
        return "ok", ""
    else:
        normalized = "cuda:0" if normalized == "cuda" else normalized
    raw_free = cuda_free_gib(normalized, python_executable, cached_only=cached_only)
    cap = _global_vram_cap_gib()
    free = min(float(raw_free), cap) if (raw_free is not None and cap is not None) else raw_free
    if free is None or free >= SURFACE_MIN_FREE_GPU_GIB:
        return "ok", ""
    found = f"{free:.1f}"
    capped = cap is not None and free <= cap + 1e-9
    if explicit:
        if capped:
            return "block", (
                f"DDSurfer needs at least {SURFACE_MIN_FREE_GPU_GIB:g} GiB free GPU memory "
                f"(effective budget {found} GiB under SLICERDSPACE_MAX_VRAM_GIB={cap:g} GiB). "
                "Set the surface device to CPU or raise SLICERDSPACE_MAX_VRAM_GIB."
            )
        return "block", (
            f"DDSurfer needs at least {SURFACE_MIN_FREE_GPU_GIB:g} GiB free GPU memory (found {found} GiB). "
            "Set the surface device to CPU or free GPU memory."
        )
    if capped:
        return "cpu", (
            f"DDSurfer needs at least {SURFACE_MIN_FREE_GPU_GIB:g} GiB free GPU memory "
            f"but effective budget is {found} GiB (capped by SLICERDSPACE_MAX_VRAM_GIB={cap:g} GiB); "
            "the surface stage runs on CPU."
        )
    return "cpu", (
        f"DDSurfer needs at least {SURFACE_MIN_FREE_GPU_GIB:g} GiB free GPU memory but only {found} GiB is free; "
        "the surface stage runs on CPU. Free GPU memory to use the GPU."
    )


def _check_spec(spec: DependencySpec, platform_name: str) -> DependencyStatus:
    details: dict[str, Any] = {}
    available = False

    if spec.kind == "python":
        assert spec.python_import
        python_executable = spec.python_executable
        python_path_entries = tuple(path for path in spec.python_path_entries if path)
        distribution_name = _python_distribution_name(spec.python_package or "")
        installed_version: Optional[str] = None
        requirement_specifier, _ = _python_requirement_details(spec.python_package or "", None)
        requirement_satisfied: Optional[bool] = None
        if python_executable is None and not python_path_entries:
            try:
                available = importlib.util.find_spec(spec.python_import) is not None
                error = None
                if available and distribution_name and requirement_specifier:
                    installed_version = importlib.metadata.version(distribution_name)
            except importlib.metadata.PackageNotFoundError as exc:
                available = False
                error = str(exc)
            except (ImportError, AttributeError, ValueError) as exc:
                available = False
                error = str(exc)
            requirement_specifier, requirement_satisfied = _python_requirement_details(
                spec.python_package or "",
                installed_version,
            )
            if available and requirement_satisfied is False:
                available = False
                error = (
                    f"installed {distribution_name} {installed_version} does not satisfy "
                    f"{requirement_specifier}"
                )
            details = {
                "import": spec.python_import,
                "package": spec.python_package,
                "install_requirement": spec.python_install_requirement or spec.python_package,
                "python_executable": sys.executable,
                "pythonpath": [],
                "detected_source": "current Python" if available else "not found",
                "installed_version": installed_version,
                "version_specifier": requirement_specifier,
                "version_satisfied": requirement_satisfied,
                "error": error,
            }
        else:
            python_path = python_executable or Path(sys.executable)
            python_path_strs = tuple(path.as_posix() for path in python_path_entries)
            dist_for_req = distribution_name if requirement_specifier else None
            batch_cache = _ACTIVE_PYTHON_PROBE_CACHE.get()
            batch_key = (python_path.as_posix(), python_path_strs, spec.python_import, dist_for_req)
            if batch_cache is not None and batch_key in batch_cache:
                probe_details = batch_cache[batch_key]
                available = bool(probe_details.get("available"))
                installed_version = probe_details.get("version")
                error = probe_details.get("error")
            else:
                env = python_tool_environment(python_path)
                if python_path_entries:
                    env["PYTHONPATH"] = os.pathsep.join(python_path_strs) + os.pathsep + env.get("PYTHONPATH", "")
                prepend_paths = [*python_path_strs, *_bundled_prepend_paths(python_path)]
                probe = (
                    "import importlib.metadata, importlib.util, json, sys\n"
                    f"sys.path[:0] = {ascii(prepend_paths)}\n"
                    f"available = importlib.util.find_spec({spec.python_import!r}) is not None\n"
                    f"distribution = {dist_for_req!r}\n"
                    "version = importlib.metadata.version(distribution) if available and distribution else None\n"
                    "print(json.dumps({'available': available, 'version': version}))\n"
                )
                try:
                    completed = subprocess.run(
                        _python_probe_command(python_path, probe),
                        check=True,
                        capture_output=True,
                        env=env,
                        timeout=DEPENDENCY_PROBE_TIMEOUT_SECONDS,
                        **subprocess_no_window_kwargs(**text_subprocess_kwargs()),
                    )
                    probe_details = _parse_json_probe_output(completed.stdout)
                    available = bool(probe_details.get("available"))
                    installed_version = probe_details.get("version")
                    error = None
                except subprocess.TimeoutExpired as exc:
                    available = False
                    error = _probe_timeout_error(exc)
                except Exception as exc:
                    available = False
                    error = str(exc)
            requirement_specifier, requirement_satisfied = _python_requirement_details(
                spec.python_package or "",
                installed_version,
            )
            if available and requirement_satisfied is False:
                available = False
                error = (
                    f"installed {distribution_name} {installed_version} does not satisfy "
                    f"{requirement_specifier}"
                )
            details = {
                "import": spec.python_import,
                "package": spec.python_package,
                "install_requirement": spec.python_install_requirement or spec.python_package,
                "python_executable": python_path.as_posix(),
                "pythonpath": [path.as_posix() for path in python_path_entries],
                "detected_source": "configured Python/PYTHONPATH" if available else "not found",
                "installed_version": installed_version,
                "version_specifier": requirement_specifier,
                "version_satisfied": requirement_satisfied,
                "error": error,
            }
    elif spec.kind == "command":
        assert spec.command
        found, detected_source, checked_locations = _resolve_command_with_source(spec, platform_name)
        available = found is not None
        details = {
            "command": spec.command,
            "resolved": found,
            "bin_dir": spec.bin_dir.as_posix() if spec.bin_dir else None,
            "detected_source": detected_source,
            "checked_locations": checked_locations,
        }
    elif spec.kind == "env":
        values = {name: os.environ.get(name) for name in spec.env_vars}
        if spec.path is not None:
            if spec.path_kind == "file":
                available = spec.path.is_file()
            elif spec.path_kind == "nonempty_dir":
                available = spec.path.is_dir() and any(spec.path.iterdir())
            else:
                available = spec.path.is_dir()
            details = {
                "env": values,
                "resolved": spec.path.as_posix(),
                "notes": spec.notes,
                "detected_source": spec.discovery_source if available else "not found",
                "checked_locations": [spec.path.as_posix()],
            }
        elif spec.key == "env:freesurfer_home":
            resolved, detected_source, checked_locations = _resolve_freesurfer_home_with_source(platform_name)
            available = resolved is not None
            details = {
                "env": values,
                "resolved": resolved.as_posix() if resolved else None,
                "notes": spec.notes,
                "detected_source": detected_source,
                "checked_locations": checked_locations,
            }
        else:
            available = any(value for value in values.values())
            detected_source = next((f"env:{name}" for name, value in values.items() if value), "not found")
            details = {"env": values, "notes": spec.notes, "detected_source": detected_source}
    elif spec.kind == "device":
        requested_device = spec.device or "cpu"
        if requested_device in {"cpu", ""}:
            available = True
            details = {
                "requested_device": requested_device,
                "python_executable": (spec.python_executable or Path(sys.executable)).as_posix(),
                "detected_source": "configured device",
            }
        elif requested_device == "auto":
            try:
                resolved = resolve_auto_torch_device(requested_device, spec.python_executable, spec.python_path_entries)
                available = True
                details = {"requested_device": requested_device, "resolved_device": resolved,
                           "python_executable": (spec.python_executable or Path(sys.executable)).as_posix(),
                           "detected_source": "auto"}
            except RuntimeError as exc:
                available = False
                details = {"requested_device": requested_device, "resolved_device": "unavailable",
                           "python_executable": (spec.python_executable or Path(sys.executable)).as_posix(),
                           "detected_source": "probe failed", "error": str(exc)}
        elif requested_device in {"mps", "mps:0"}:
            available, details = _check_mps_device(
                spec.python_executable,
                spec.python_path_entries,
            )
            details["requested_device"] = requested_device
            details["detected_source"] = "MPS runtime" if available else "not found"
        elif requested_device.startswith("cuda"):
            available, details = _check_cuda_device(
                requested_device,
                spec.python_executable,
                spec.python_path_entries,
            )
            torch_ver_str = str(details.get("torch_version") or "")
            is_cpu_only_torch = bool(
                not available
                and details.get("torch_importable")
                and (not details.get("torch_cuda_build") or "+cpu" in torch_ver_str.lower())
            )
            if available:
                details["detected_source"] = "CUDA runtime"
            elif is_cpu_only_torch:
                details["cpu_only_torch"] = True
                details["detected_source"] = "CPU-only PyTorch"
                details["notes"] = (
                    f"CPU-only PyTorch ({torch_ver_str or 'unknown'}) is installed (torch.version.cuda is None); "
                    "CUDA-enabled PyTorch installation/configuration is required."
                )
            elif details.get("cuda_kernel_error"):
                details["detected_source"] = "CUDA kernel probe failed"
                details["notes"] = (
                    f"CUDA device {requested_device} failed kernel execution probe: "
                    f"{details['cuda_kernel_error']}"
                )
            else:
                details["detected_source"] = "not found"
        else:
            available = False
            details = {
                "requested_device": requested_device,
                "python_executable": (spec.python_executable or Path(sys.executable)).as_posix(),
                "detected_source": "not found",
                "error": "Only cpu, auto, mps, cuda, and cuda:N are supported by the environment doctor.",
            }
    elif spec.kind == "path" and spec.path_kind == "wma_native_source":
        from tractography.wma import inspect_wma_backend

        assert spec.path
        details = {"execution_backend": "native", "path": spec.path.as_posix(), "path_kind": "dir",
                   "detected_source": spec.discovery_source}
        try:
            backend = inspect_wma_backend(spec.path, execution_backend="native", platform=platform_name)
            available = backend["available"]
            details.update(backend)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            details["error"] = str(exc)
    elif spec.kind == "path":
        assert spec.path
        checked_locations = [spec.path.as_posix()]
        resolved_path = spec.path
        if spec.path_kind == "dir":
            available = spec.path.is_dir()
        elif spec.path_kind == "nonempty_dir":
            available = spec.path.is_dir() and any(spec.path.iterdir())
        else:
            available = spec.path.is_file()
        detected_source = spec.discovery_source if available else "not found"
        if not available and spec.common_paths:
            fallback, extra_checked = _first_existing_path(spec.common_paths, kind=spec.path_kind)
            checked_locations.extend(location for location in extra_checked if location not in checked_locations)
            if fallback is not None:
                resolved_path = fallback
                available = True
                detected_source = "common path"
        details = {
            "path": resolved_path.as_posix(),
            "path_kind": spec.path_kind,
            "notes": spec.notes,
            "detected_source": detected_source,
            "checked_locations": checked_locations,
        }
    elif spec.kind == "setting":
        available = False
        details = {"notes": spec.notes, "detected_source": "not configured"}
    else:
        details = {"notes": spec.notes, "detected_source": spec.discovery_source or "unknown"}

    if spec.kind == "device" and platform_name == "Windows":
        details["windows_gpu_note"] = WINDOWS_GPU_NOTE  # D8
    install_hint = ""
    if not available:
        if spec.kind == "device" and details.get("cpu_only_torch"):
            ver = details.get("torch_version") or "unknown"
            base_hint = (
                f"Installed PyTorch ({ver}) is CPU-only (torch.version.cuda is None). "
                "Install/configure a CUDA-enabled PyTorch build (e.g. via the Slicer PyTorch extension "
                "or matching CUDA wheel index), or select CPU."
            )
            install_hint = base_hint + " " + WINDOWS_GPU_NOTE if platform_name == "Windows" else base_hint
        elif spec.kind == "device" and details.get("cuda_kernel_error"):
            base_hint = (
                f"CUDA kernel execution failed on {details.get('requested_device') or spec.device} "
                f"({details['cuda_kernel_error']}). Install a CUDA-enabled PyTorch build compatible with "
                "this GPU architecture, choose a usable GPU index, or select CPU."
            )
            install_hint = base_hint + " " + WINDOWS_GPU_NOTE if platform_name == "Windows" else base_hint
        else:
            install_hint = _install_hint(spec, platform_name)
    return DependencyStatus(
        key=spec.key,
        kind=spec.kind,
        label=spec.label,
        status="available" if available else "missing",
        required=spec.required,
        targets=spec.targets,
        details=details,
        install_hint=install_hint,
        install_group=spec.install_group,
    )


_DEFAULT_CHECK_SPEC = _check_spec


def _batch_probe_python_specs(specs: Iterable[DependencySpec]) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Batch external Python package probes per interpreter so one startup covers multiple imports."""
    grouped: dict[tuple[Path, tuple[Path, ...]], dict[tuple[str, Optional[str]], None]] = {}
    for spec in specs:
        if spec.kind != "python" or not spec.python_import:
            continue
        python_path_entries = tuple(path for path in spec.python_path_entries if path)
        if spec.python_executable is None and not python_path_entries:
            continue
        python_path = spec.python_executable or Path(sys.executable)
        distribution_name = _python_distribution_name(spec.python_package or "")
        requirement_specifier, _ = _python_requirement_details(spec.python_package or "", None)
        dist_for_req = distribution_name if requirement_specifier else None
        grouped.setdefault((python_path, python_path_entries), {})[(spec.python_import, dist_for_req)] = None

    results: dict[tuple[Any, ...], dict[str, Any]] = {}
    for (python_path, python_path_entries), query_map in grouped.items():
        if len(query_map) < 2:
            continue
        queries = list(query_map.keys())
        python_path_strs = tuple(path.as_posix() for path in python_path_entries)
        env = python_tool_environment(python_path)
        if python_path_entries:
            env["PYTHONPATH"] = os.pathsep.join(python_path_strs) + os.pathsep + env.get("PYTHONPATH", "")
        prepend_paths = [*python_path_strs, *_bundled_prepend_paths(python_path)]
        probe = (
            "import importlib.metadata, importlib.util, json, sys\n"
            f"sys.path[:0] = {ascii(prepend_paths)}\n"
            "out = {}\n"
            f"for mod_name, dist_name in {ascii(queries)}:\n"
            "    try:\n"
            "        avail = importlib.util.find_spec(mod_name) is not None\n"
            "        ver = importlib.metadata.version(dist_name) if avail and dist_name else None\n"
            "        out[f'{mod_name}|{dist_name or \"\"}'] = {'available': avail, 'version': ver, 'error': None}\n"
            "    except Exception as exc:\n"
            "        out[f'{mod_name}|{dist_name or \"\"}'] = {'available': False, 'version': None, 'error': str(exc)}\n"
            "print(json.dumps(out))\n"
        )
        try:
            completed = subprocess.run(
                _python_probe_command(python_path, probe),
                check=True,
                capture_output=True,
                env=env,
                timeout=DEPENDENCY_PROBE_TIMEOUT_SECONDS,
                **subprocess_no_window_kwargs(**text_subprocess_kwargs()),
            )
            payload = _parse_json_probe_output(completed.stdout)
            if isinstance(payload, dict):
                for mod_name, dist_name in queries:
                    entry = payload.get(f"{mod_name}|{dist_name or ''}")
                    if isinstance(entry, dict):
                        results[(python_path.as_posix(), python_path_strs, mod_name, dist_name)] = entry
        except Exception:
            # Leave uncached so individual per-spec fallback captures the exact per-spec error cleanly.
            continue
    return results


def _native_tensor_status(targets: tuple[str, ...], config: Optional["EnvironmentDoctorConfig"] = None, *,
                          in_process: bool = False) -> DependencyStatus:
    """Verify the pure-Python DTI estimator is importable and passes synthetic recovery."""
    del config, in_process
    try:
        from shared.dti_estimator import self_check

        report = self_check()
        found = report.get("status") == "ok"
        error = ""
    except Exception as exc:
        report = {}
        found = False
        error = str(exc)
    return DependencyStatus(
        key="native_tensor_fit",
        kind="setting",
        label="Pure-Python DTI estimator",
        status="available" if found else "missing",
        required=True,
        targets=targets,
        details={**report, "error": error},
        install_group="python",
        install_hint="" if found else "Install numpy and pynrrd in the active Python environment.",
    )


def run_environment_doctor(config: EnvironmentDoctorConfig, *, _probe_cache=None, progress_callback=None) -> EnvironmentDoctorResult:
    platform_name = _effective_platform_name(config)
    host_platform = platform.system() or "unknown"
    targets = _clean_targets(config.targets)
    checked_python_path = resolve_config_python_executable(config)
    checked_python = checked_python_path.as_posix()
    specs = build_dependency_specs(config)
    if _probe_cache is None:
        _probe_cache = {}
    post_checks = (
        int('surface_postprocess' in targets)
        + int("microstructure_dki" in targets and config.dki_fit_method.upper().startswith("MKCURVE"))
        + int(bool(config.brain_mask_required))
    )
    total_steps = max(1, len(specs) + post_checks)
    step_index = 0

    def report_progress(label: str) -> None:
        nonlocal step_index
        step_index += 1
        if callable(progress_callback):
            progress_callback(min(step_index, total_steps), total_steps, label)

    def check(spec):
        # Targets and requiredness affect reporting, not the actual probe.
        report_progress(spec.label or spec.key)
        key = replace(spec, targets=(), required=False)
        if key not in _probe_cache:
            _probe_cache[key] = _check_spec(spec, platform_name)
        checked = _probe_cache[key]
        if checked.targets == spec.targets and checked.required == spec.required:
            return checked
        return replace(checked, targets=spec.targets, required=spec.required)

    batch_probe_results = _batch_probe_python_specs(specs) if _check_spec is _DEFAULT_CHECK_SPEC else {}
    token = _ACTIVE_CUDA_PROBE_CACHE.set(_probe_cache)
    batch_token = _ACTIVE_PYTHON_PROBE_CACHE.set(batch_probe_results)
    try:
        statuses = tuple(check(spec) for spec in specs)
    finally:
        _ACTIVE_PYTHON_PROBE_CACHE.reset(batch_token)
        _ACTIVE_CUDA_PROBE_CACHE.reset(token)
    if 'surface_postprocess' in targets:
        report_progress('Surface postprocessing components')
        from shared.surface_runtime import inspect_surface_runtime
        surface = inspect_surface_runtime(config.postprocess_runtime, config.postprocess_freesurfer_home,
                                          config.postprocess_license_file, python_bin=checked_python_path,
                                          asset_root=config.model_assets_dir)  # b2-os F4
        statuses += (
            DependencyStatus(key='surface_postprocess_runtime', kind='setting', label='Surface postprocessing components',
                status='available' if surface['components_available'] else 'missing', required=True,
                targets=('surface_postprocess',), details=surface, install_group='surface-runtime',
                install_hint=_surface_runtime_hint(surface)),
            DependencyStatus(key='surface_postprocess_license', kind='setting', label='Personal FreeSurfer activation',
                status='available' if surface['license_available'] else 'missing', required=True,
                targets=('surface_postprocess',), details={'notes': 'Set the activation file or FS_LICENSE; it is not downloaded or included in the runtime.'},
                install_group='freesurfer-license', install_hint='Register for your own FreeSurfer activation file and select it in Environment paths, or set FS_LICENSE.'),
        )
    if _check_spec is _DEFAULT_CHECK_SPEC:
        statuses += _runtime_compatibility_statuses(specs, statuses)
        statuses += _linux_glibc_floor_statuses(specs, statuses, host_platform=host_platform)
    if "microstructure_dki" in targets and config.dki_fit_method.upper().startswith("MKCURVE"):
        report_progress('MK-Curve backend')
        matlab_reference = config.dki_fit_method.upper() == "MKCURVE_MATLAB"
        if matlab_reference:
            from microstructure.mkcurve_matlab import inspect_mkcurve_backend
        else:
            from microstructure.mkcurve import inspect_mkcurve_backend
        backend = inspect_mkcurve_backend(config.dki_matlab_executable, config.dki_mkcurve_root)
        statuses += (DependencyStatus(
            key="dki_mkcurve_backend", kind="setting", label="MK-Curve MATLAB reference" if matlab_reference else "MK-Curve Python port",
            status="available" if backend["available"] else "missing", required=True,
            targets=("microstructure_dki",), details=backend, install_group="mkcurve",
            install_hint=("Configure Advanced MATLAB and author MK-Curve source paths; no fallback is used."
                          if matlab_reference else "Bundled Python port uses NumPy/SciPy/nibabel; verify runtime resource installation."),
        ),)
    if config.brain_mask_required:
        report_progress('Selected brain-mask backend')
        from shared.brain_mask import brain_mask_config_from_options, inspect_brain_mask_backend
        masking = inspect_brain_mask_backend(brain_mask_config_from_options(config), system=platform_name)
        mask_targets = tuple(target for target in targets if target in {
            "validation", "preprocessing", "segmentation", "parcellation", "surface",
            "microstructure", "microstructure_freewater", "microstructure_noddi", "microstructure_dki", "tractography"})
        if mask_targets:
            statuses += (DependencyStatus(
                key="brain_mask_backend", kind="setting", label="Selected brain-mask backend",
                status="available" if masking["available"] and config.brain_mask_backend != "provided" else "missing",
                required=True, targets=mask_targets, details=masking,
                install_hint="Use Environment and installation to prepare PNL CNN, or provide a native mask (select Provided mask only in Advanced settings > Preprocessing & mask).",
                install_group="brain_mask"),)
    status_by_key = {item.key: item for item in statuses}

    target_statuses: list[TargetEnvironmentStatus] = []
    for target in targets:
        related = [item for item in statuses if target in item.targets]
        missing_required = tuple(item.key for item in related if item.required and item.status == "missing")
        missing_optional = tuple(item.key for item in related if not item.required and item.status == "missing")
        target_statuses.append(
            TargetEnvironmentStatus(
                target=target,
                status="blocked" if missing_required else "runnable",
                missing_required=missing_required,
                missing_optional=missing_optional,
            )
        )

    # B10: a passing Tract Querier checkout is installed from that checkout, so its pip line is not listed.
    wmql_root = status_by_key.get("path:tract_querier_root")
    wmql_checkout_passes = wmql_root is not None and wmql_root.status == "available"
    missing_python_packages = tuple(
        dict.fromkeys(
            item.details.get("install_requirement") or item.details.get("package")
            for item in statuses
            if item.kind == "python"
            and item.status == "missing"
            and not (wmql_checkout_passes and item.key == "python:tract_querier")
            and (item.details.get("install_requirement") or item.details.get("package"))
        )
    )
    missing_external_groups = tuple(
        sorted(
            {
                item.install_group
                for item in statuses
                if item.status == "missing" and item.install_group
                and (item.kind != "python" or not item.details.get("package"))
            }
        )
    )
    blocker_count = sum(1 for item in statuses if item.required and item.status == "missing")

    from shared.algorithm_selection import algorithms
    tracking = algorithms(config.tractography_backend)
    backend_blockers = {}
    if len(tracking) > 1 and 'tractography' in targets:
        for backend in tracking:
            variant = run_environment_doctor(replace(config, tractography_backend=backend), _probe_cache=_probe_cache)
            backend_blockers[backend] = blocked_target_reasons(variant)

    return EnvironmentDoctorResult(
        platform=platform_name,
        host_platform=host_platform,
        python_executable=checked_python,
        targets=targets,
        statuses=statuses,
        target_statuses=tuple(target_statuses),
        blocker_count=blocker_count,
        missing_python_packages=missing_python_packages,
        missing_external_groups=missing_external_groups,
        tracking_backend_blockers=backend_blockers,
    )


def summarize_environment_doctor(result: EnvironmentDoctorResult) -> str:
    lines = [
        f"Environment doctor: {len(result.runnable_targets)} runnable target(s), "
        f"{len(result.blocked_targets)} blocked target(s), {result.blocker_count} missing required item(s).",
    ]
    if result.runnable_targets:
        lines.append("Runnable: " + ", ".join(result.runnable_targets))
    if result.blocked_targets:
        lines.append("Blocked: " + ", ".join(result.blocked_targets))
    for target in result.target_statuses:
        if target.missing_required:
            lines.append(f"- {target.target}: missing {', '.join(target.missing_required)}")
    for backend, blockers in result.tracking_backend_blockers.items():
        reason = blockers.get('tractography')
        lines.append(f"- tractography.{backend}: {reason or 'dependencies available'}")
    return "\n".join(lines)


def blocked_target_reasons(result: EnvironmentDoctorResult) -> dict[str, str]:
    """Return target -> human-readable preflight blocker reason."""

    status_by_key = {item.key: item for item in result.statuses}
    reasons: dict[str, str] = {}
    for target in result.target_statuses:
        if target.status != "blocked":
            continue
        missing = []
        for key in target.missing_required:
            dependency = status_by_key.get(key)
            if dependency is None:
                missing.append(key)
                continue
            source = dependency.details.get("detected_source")
            source_suffix = f" ({source})" if source else ""
            missing.append(f"{dependency.label}{source_suffix}")
        reasons[target.target] = "preflight missing dependencies: " + ", ".join(missing)
    return reasons


def _shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def missing_python_install_groups(result: EnvironmentDoctorResult) -> dict[str, tuple[str, ...]]:
    """Use the interpreter that reported each missing package."""
    groups: dict[str, dict[str, None]] = {}
    for item in result.statuses:
        if item.kind != "python" or item.status != "missing":
            continue
        requirement = item.details.get("install_requirement") or item.details.get("package")
        if not requirement or requirement not in result.missing_python_packages:
            continue
        python = item.details.get("python_executable") or result.python_executable or "python3"
        groups.setdefault(python, {})[requirement] = None
    return {python: tuple(requirements) for python, requirements in groups.items()}


def _powershell_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def write_environment_report(result: EnvironmentDoctorResult, output_dir: Path) -> dict[str, Path]:
    """Write JSON report plus user-editable install helper scripts."""

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "environment_doctor.json"
    report_path.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    profile_path = output_dir / "dependency_profile.json"

    groups = missing_python_install_groups(result)
    sh_path = output_dir / "install_missing_python.sh"
    ps1_path = output_dir / "install_missing_python.ps1"
    notes_path = output_dir / "install_external_tools.md"
    default_python = result.python_executable or "python3"
    sh_lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    ps1_lines = ['$ErrorActionPreference = "Stop"']
    for python, requirements in groups.items():
        shell_python = _shell_quote(python)
        powershell_python = _powershell_quote(python)
        if python == default_python:
            sh_lines.append(f'if [[ -z "${{PYTHON_BIN:-}}" ]]; then PYTHON_BIN={shell_python}; fi')
            ps1_lines.append(f'if (-not $env:PYTHON_BIN) {{ $env:PYTHON_BIN = {powershell_python} }}')
            shell_python, powershell_python = '"$PYTHON_BIN"', "$env:PYTHON_BIN"
        sh_lines.append(f"{shell_python} -m pip install " + " ".join(map(_shell_quote, requirements)))
        ps1_lines.append(f"& {powershell_python} -m pip install " + " ".join(map(_powershell_quote, requirements)))
        ps1_lines.append("if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }")
    if not groups:
        sh_lines.append('echo "No missing Python packages were detected for the selected targets."')
        ps1_lines.append('Write-Host "No missing Python packages were detected for the selected targets."')
    sh_lines.append("")
    ps1_lines.append("")
    sh_path.write_text("\n".join(sh_lines), encoding="utf-8")
    ps1_path.write_text("\n".join(ps1_lines), encoding="utf-8")

    missing_external = [
        item
        for item in result.statuses
        if item.status == "missing" and item.kind != "python"
    ]
    note_lines = [
        "# SlicerDSpace External Tool Install Notes",
        "",
        "These items cannot be installed safely without user/platform-specific choices such as admin access, license files, model data, or conda/container policy.",
        "",
    ]
    if not missing_external:
        note_lines.append("No missing external tools/resources were detected for the selected targets.")
    for item in missing_external:
        note_lines.extend(
            [
                f"## {item.label}",
                "",
                f"- Key: `{item.key}`",
                f"- Required: `{item.required}`",
                f"- Targets: `{', '.join(item.targets)}`",
                f"- Detected source: `{item.details.get('detected_source', 'not found')}`",
                # B10: a multi-line hint (for example a Teem error) would end the Markdown bullet; keep it on one line.
                f"- Suggested fix: {' '.join((item.install_hint or '').split()) or 'See docs/setup/EXTERNAL_DEPENDENCIES.md.'}",
                "",
            ]
        )
        checked_locations = item.details.get("checked_locations") or ()
        if checked_locations:
            note_lines.extend(["Checked locations:", ""])
            note_lines.extend(f"- `{location}`" for location in checked_locations)
            note_lines.append("")
    notes_path.write_text("\n".join(note_lines) + "\n", encoding="utf-8")
    profile_payload = {
        "kind": "slicerdsurfer_dependency_profile",
        "version": 1,
        "schema": "slicerddsurfer.dependency_profile.v1",
        "platform": result.platform,
        "host_platform": result.host_platform,
        "python_executable": result.python_executable,
        "current_scan": result.to_dict(),
        "install_helpers": {
            "python_sh": sh_path.as_posix(),
            "python_ps1": ps1_path.as_posix(),
            "external_notes": notes_path.as_posix(),
        },
        "portability_policy": {
            "paths_are_hints": True,
            "revalidate_after_import": True,
            "reason": (
                "External tool paths may not exist or may point to incompatible installations on another machine. "
                "Importing a profile should be followed by a fresh environment doctor scan."
            ),
        },
        "platform_notes": {
            "Linux": "Prefer distribution packages, conda modules, or documented local installs; never auto-install licensed tools silently.",
            "Darwin": "Use Homebrew/conda where supported and verify app-bundle paths such as Slicer and MRtrix3.",
            "Windows": "Prefer Slicer Python for Python packages and WSL2/conda/container backends for MRtrix/FSL-style tools.",
        },
    }
    profile_path.write_text(json.dumps(profile_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    try:
        sh_path.chmod(0o755)
    except OSError:
        pass

    return {"json": report_path, "profile": profile_path, "python_sh": sh_path, "python_ps1": ps1_path, "external_notes": notes_path}


__all__ = [
    "DependencySpec",
    "DependencyStatus",
    "EnvironmentDoctorConfig",
    "EnvironmentDoctorResult",
    "TargetEnvironmentStatus",
    "build_dependency_specs",
    "blocked_target_reasons",
    "run_environment_doctor",
    "resolve_auto_torch_device",
    "resolve_freesurfer_home",
    "summarize_environment_doctor",
    "write_environment_report",
]
