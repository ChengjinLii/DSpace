"""Resolve optional FreeSurfer / native surface postprocessing runtimes."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess

from anatomy.surface.backend_bridge import BACKEND_ROOT, backend_environment, python_executable, sha256
from shared.external_process import subprocess_no_window_kwargs, text_subprocess_kwargs


def default_surface_runtime() -> Path:
    path = BACKEND_ROOT / "postprocessing/core/config.py"
    spec = importlib.util.spec_from_file_location("_ddsurfer_surface_runtime_config", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module.default_prefix()


def is_valid_surface_runtime_dir(cand) -> bool:
    """Return True if cand has a valid runtime.json and all listed files exist."""
    cand = Path(cand)
    manifest_file = cand / "runtime.json"
    bin_dir = cand / "bin"
    if not cand.is_dir() or not manifest_file.is_file() or not bin_dir.is_dir():
        return False
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if manifest.get("activation_key_included") is not False:
            return False
        files = manifest.get("files")
        if files is not None:
            if not isinstance(files, dict) or not files:
                return False
            return all((cand / rel).is_file() for rel in files)
        return any(p.is_file() for p in bin_dir.iterdir())
    except (OSError, ValueError, TypeError):
        return False


class SurfaceRuntimeMissing(RuntimeError):
    """Raised when no surface postprocessing runtime or FreeSurfer installation is available."""


def bundled_surface_runtime(system=None, machine=None):
    return None


def surface_runtime_macos_block(system=None, machine=None):
    return None


def surface_runtime_block_reason(backend, home):
    return None


def _resolve_surface_runtime_source(runtime=None, freesurfer_home=None):
    if runtime is not None:
        return "native", Path(runtime).expanduser().resolve(), "explicit"
    if freesurfer_home is not None:
        home = Path(freesurfer_home).expanduser().resolve()
        return ("native" if (home / "runtime.json").is_file() else "freesurfer"), home, "explicit"
    selected = os.environ.get("DSPACE_SURFACE_RUNTIME") or os.environ.get("SLICERDSPACE_SURFACE_RUNTIME")
    if selected:
        return "native", Path(selected).expanduser().resolve(), "environment"
    from shared.environment import resolve_freesurfer_home

    home = resolve_freesurfer_home()
    if home is not None:
        return ("native" if (home / "runtime.json").is_file() else "freesurfer"), home, "freesurfer_home"
    return "native", default_surface_runtime(), "default"


def resolve_surface_runtime(runtime=None, freesurfer_home=None):
    backend, home, _ = _resolve_surface_runtime_source(runtime, freesurfer_home)
    return backend, home


def surface_runtime_state(runtime=None, freesurfer_home=None, *, asset_root=None):
    backend, home, source = _resolve_surface_runtime_source(runtime, freesurfer_home)
    explicit = source in ("explicit", "environment", "freesurfer_home")
    state = dict(
        state="missing",
        remedy="none",
        macos_required="",
        macos_current="",
        download_bytes=0,
        backend=backend,
        home=str(home),
        explicit=explicit,
        reason="",
        reason_zh="",
        hint="",
        hint_zh="",
    )
    if backend == "freesurfer":
        if (home / "build-stamp.txt").is_file():
            state["state"] = "ready"
    elif is_valid_surface_runtime_dir(home):
        state["state"] = "ready"
    return state


def surface_postprocess_os_skip(backend_paths=None):
    return None


def surface_runtime_identity(runtime=None, freesurfer_home=None):
    backend, home = resolve_surface_runtime(runtime, freesurfer_home)
    record = home / ("runtime.json" if backend == "native" else "build-stamp.txt")
    return dict(backend=backend, home=str(home), record_sha256=sha256(record) if record.is_file() else None)


def surface_runtime_semantic_key(identity):
    if not isinstance(identity, dict):
        return None
    return dict(backend=identity.get("backend"), record_sha256=identity.get("record_sha256"))


def surface_runtime_matches(recorded, current) -> bool:
    if recorded is None and current is None:
        return True
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return False
    return surface_runtime_semantic_key(recorded) == surface_runtime_semantic_key(current)


def inspect_surface_runtime(
    runtime=None,
    freesurfer_home=None,
    license_file=None,
    *,
    python_bin=None,
    hemisphere="both",
    atlases="aparc,aparc.a2009s",
    asset_root=None,
):
    backend, home = resolve_surface_runtime(runtime, freesurfer_home)
    from shared.surface_license import resolve_surface_license

    license_file = resolve_surface_license(
        license_file,
        freesurfer_home=home if backend == "freesurfer" else None,
    )
    state = surface_runtime_state(runtime, freesurfer_home, asset_root=asset_root)
    components_ok = state["state"] == "ready"
    license_ok = bool(license_file and Path(license_file).is_file() and Path(license_file).stat().st_size > 0)
    return dict(
        components_available=components_ok,
        license_available=license_ok,
        available=components_ok and license_ok,
        backend=backend,
        home=str(home),
        build_required=False,
        state=state["state"],
        error="" if components_ok else f"Surface postprocessing runtime not found at {home} (set FREESURFER_HOME or DSPACE_SURFACE_RUNTIME)",
    )
