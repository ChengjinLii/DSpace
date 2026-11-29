"""Helpers for launching external scientific CLI tools cleanly from standalone Python."""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional


def resolve_external_command(name: str, bin_dir: Optional[Path] = None, *, require_executable=False) -> Optional[str]:
    """Prefer configured binaries, including Windows .exe, without shell lookup."""
    names = (
        (name + ".exe", name + ".cmd", name + ".bat", name)
        if sys.platform == "win32" and not Path(name).suffix
        else (name,)
    )
    if bin_dir is not None:
        for basename in names:
            candidate = Path(bin_dir).expanduser() / basename
            if candidate.is_file() and (not require_executable or os.access(candidate, os.X_OK)):
                return candidate.resolve().as_posix()
    found = shutil.which(name)
    if found or hasattr(shutil.which, "assert_called"):
        return found
    return None


# --- Universal Mach-O arm64 execution helper on Apple Silicon ---

ARM64_EXEC_DISABLE_ENV = "DSPACE_DISABLE_ARM64_EXEC"
_LEGACY_ARM64_EXEC_DISABLE_ENV = "SLICERDSPACE_DISABLE_ARM64_EXEC"
_ARCH = "/usr/bin/arch"
_MACHO_ARM64_CPUTYPE = 0x0100000C
_MACHO_FAT_RECORD_SIZE = {0xCAFEBABE: 20, 0xCAFEBABF: 32}


def macho_has_arm64_slice(path: Path | str) -> bool:
    """True when ``path`` is a Mach-O universal (fat) binary that holds an arm64 slice."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(8)
            if len(head) < 8:
                return False
            magic, count = struct.unpack(">II", head)
            record = _MACHO_FAT_RECORD_SIZE.get(magic)
            if record is None or not 0 < count <= 32:
                return False
            table = handle.read(record * count)
    except OSError:
        return False
    return any(
        struct.unpack(">I", table[index * record: index * record + 4])[0] == _MACHO_ARM64_CPUTYPE
        for index in range(count)
        if len(table) >= index * record + 4
    )


@functools.lru_cache(maxsize=1)
def process_is_translated() -> bool:
    """True when this process runs translated by Rosetta 2 (macOS only)."""
    if sys.platform != "darwin":
        return False
    try:
        from shared.platform_info import _sysctl_is_one

        return bool(_sysctl_is_one("sysctl.proc_translated"))
    except Exception:
        try:
            result = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "sysctl.proc_translated"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return result.returncode == 0 and result.stdout.strip() == "1"
        except (OSError, subprocess.TimeoutExpired):
            return False


def _arm64_exec_disabled(env: Optional[Mapping[str, str]]) -> bool:
    for source in (os.environ, env or {}):
        for key in (ARM64_EXEC_DISABLE_ENV, _LEGACY_ARM64_EXEC_DISABLE_ENV):
            if str(source.get(key, "")).strip().lower() in {"1", "true", "yes", "on"}:
                return True
    return False


def native_arm64_argv(argv: Iterable[Any], env: Optional[Mapping[str, str]] = None) -> list[str]:
    """Prefix ``argv`` with ``/usr/bin/arch -arm64`` when a translated macOS process runs a universal binary."""
    command = [str(part) for part in argv]
    if not command or sys.platform != "darwin" or command[0] == _ARCH or _arm64_exec_disabled(env):
        return command
    try:
        program = command[0]
        if os.sep not in program:
            program = shutil.which(program, path=(env or os.environ).get("PATH")) or program
        if not os.path.isfile(program) or not macho_has_arm64_slice(program):
            return command
        base = os.path.basename(program).lower()
        if base.startswith("python"):
            return command
        if not os.path.exists(_ARCH) or not process_is_translated():
            return command
        forwarded = [
            part
            for key, value in (env if env is not None else os.environ).items()
            if str(key).startswith("DYLD_") and value
            for part in ("-e", f"{key}={value}")
        ]
        return [_ARCH, "-arm64", *forwarded, os.path.abspath(program), *command[1:]]
    except Exception:
        return command


def interpreter_path(path: Path | str) -> Path:
    """Absolute, normalized interpreter path that keeps a virtualenv's ``bin/python`` symlink."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def startup_environment(extra_env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Return a clean copy of the process environment merged with ``extra_env``."""
    env = os.environ.copy()
    if extra_env:
        env.update({str(key): str(value) for key, value in extra_env.items() if value is not None})
    if sys.platform == "win32" and not env.get("HOME"):
        env["HOME"] = env.get("USERPROFILE") or str(Path.home())
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if sys.platform == "win32":
        from shared.hardware_adapt import WINDOWS_CUDA_ALLOC_CONF

        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", WINDOWS_CUDA_ALLOC_CONF)
    return env


def merged_startup_environment(extra_env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Alias used at call sites where an existing env dict is extended."""
    return startup_environment(extra_env)


def rename_with_retry(
    src: Path | str,
    dst: Path | str,
    *,
    timeout: float = 5.0,
    interval: float = 0.1,
) -> Path:
    """Rename ``src`` to ``dst``, retrying transient PermissionError (e.g. Windows AV/indexer locks)."""
    source = Path(src)
    target = Path(dst)
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        try:
            source.rename(target)
            return target
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(max(0.01, float(interval)))


def _path_parts(value: Optional[str]) -> list[str]:
    if not value:
        return []
    return [part for part in value.split(os.pathsep) if part]


def _dedupe_paths(paths: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for path in paths:
        if not path:
            continue
        key = os.path.normpath(path)
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def text_subprocess_kwargs(**overrides: object) -> dict[str, object]:
    """Return kwargs for a UTF-8 text-mode ``subprocess.run``/``Popen`` call."""
    return {"text": True, "encoding": "utf-8", "errors": "replace", **overrides}


def subprocess_no_window_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return Windows CREATE_NO_WINDOW subprocess kwargs merged with ``overrides``."""
    kwargs = dict(overrides)
    if sys.platform == "win32" or os.name == "nt":
        flag = int(getattr(subprocess, "CREATE_NO_WINDOW", 0) or 0)
        if flag:
            kwargs["creationflags"] = int(kwargs.get("creationflags", 0) or 0) | flag
    return kwargs


def needs_windows_ascii_staging(*paths: Path | str | None) -> bool:
    """True on Windows when any supplied path contains non-ASCII characters.

    Native C/C++ libraries built without UTF-8 manifests (ITK/SimpleITK ``fopen``,
    MRtrix3, VTK legacy readers) interpret ``const char*`` in the active ANSI code
    page on Windows. Staging through an ASCII temporary directory avoids corruption.
    """
    if sys.platform != "win32":
        return False
    for item in paths:
        if item is None:
            continue
        text = str(item)
        if text and not text.isascii():
            return True
    return False


def _windows_short_path(path: Path) -> Optional[Path]:
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        get_short = ctypes.windll.kernel32.GetShortPathNameW
        get_short.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
        get_short.restype = ctypes.c_uint32
        raw = str(path)
        size = get_short(raw, None, 0)
        if size <= 0:
            return None
        buf = ctypes.create_unicode_buffer(size)
        written = get_short(raw, buf, size)
        if 0 < written < size and buf.value.isascii():
            return Path(buf.value)
    except Exception:
        return None
    return None


@contextmanager
def windows_ascii_temp_dir(prefix: str = "dspace_") -> Iterator[Path]:
    """Create and clean up a guaranteed pure-ASCII temporary directory on Windows."""
    created: Optional[Path] = None
    candidates: list[Path] = []
    default_tmp = Path(tempfile.gettempdir())
    if str(default_tmp).isascii():
        candidates.append(default_tmp)
    if sys.platform == "win32":
        public = os.environ.get("PUBLIC")
        if public:
            candidates.append(Path(public) / "Temp")
        program_data = os.environ.get("ProgramData")
        if program_data:
            candidates.append(Path(program_data) / "DSpace" / "tmp")
        sys_root = os.environ.get("SystemRoot")
        if sys_root:
            candidates.append(Path(sys_root) / "Temp")
        sys_drive = os.environ.get("SystemDrive") or "C:"
        candidates.append(Path(f"{sys_drive}\\Temp"))

    seen: set[str] = set()
    for base in candidates:
        key = os.path.normcase(str(base))
        if key in seen or not str(base).isascii():
            continue
        seen.add(key)
        try:
            base.mkdir(parents=True, exist_ok=True)
            cand = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))
            if str(cand).isascii():
                created = cand
                break
            shutil.rmtree(cand, ignore_errors=True)
        except OSError:
            continue

    if created is None:
        fallback = Path(tempfile.mkdtemp(prefix=prefix))
        short = _windows_short_path(fallback)
        if short is not None and str(short).isascii():
            created = short
            cleanup_target = fallback
        else:
            created = fallback
            cleanup_target = fallback
    else:
        cleanup_target = created

    try:
        yield created
    finally:
        shutil.rmtree(cleanup_target, ignore_errors=True)


def link_or_copy_file(src: Path | str, dst: Path | str) -> Path:
    """Hardlink ``src`` to ``dst`` when on the same volume, else copy file contents."""
    source = Path(src)
    target = Path(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
        return target
    except OSError:
        shutil.copyfile(source, target)
        return target


def copy_file_atomic(src: Path | str, dst: Path | str) -> Path:
    """Copy ``src`` onto ``dst`` atomically (safe across volumes and Unicode destinations)."""
    source = Path(src)
    target = Path(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".stage-", suffix=target.suffix or ".tmp", dir=str(target.parent))
    os.close(fd)
    temporary = Path(tmp_name)
    try:
        shutil.copyfile(source, temporary)
        deadline = time.monotonic() + 5.0
        while True:
            try:
                os.replace(temporary, target)
                break
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        return target
    finally:
        temporary.unlink(missing_ok=True)


def external_python_environment(
    extra_env: Optional[Mapping[str, str]] = None,
    *,
    path_prepend: Optional[Iterable[Path | str]] = None,
) -> dict[str, str]:
    """Return a clean environment for external Python-based command-line tools."""
    env = startup_environment()
    for key in (
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONNOUSERSITE",
        "PYTHONEXECUTABLE",
        "PYTHONUSERBASE",
    ):
        env.pop(key, None)

    prepend = [
        str(Path(path).expanduser()) if os.name == "nt" else Path(path).expanduser().as_posix()
        for path in (path_prepend or [])
    ]
    if prepend:
        parts = prepend + _path_parts(env.get("PATH"))
        env["PATH"] = os.pathsep.join(_dedupe_paths(parts))

    if extra_env:
        env.update({str(key): str(value) for key, value in extra_env.items() if value is not None})
    if sys.platform == "win32" and not env.get("HOME"):
        env["HOME"] = env.get("USERPROFILE") or str(Path.home())
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if sys.platform == "win32":
        from shared.hardware_adapt import WINDOWS_CUDA_ALLOC_CONF

        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", WINDOWS_CUDA_ALLOC_CONF)
    return env


def python_tool_environment(
    python_executable: Path | str,
    extra_env: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Build subprocess environment for a target Python interpreter."""
    path = Path(python_executable).expanduser().absolute()
    return external_python_environment(extra_env, path_prepend=[path.parent])


# --- Unified environment for MRtrix scripts and FSL tools ---

FSL_OUTPUT_TYPE = "NIFTI_GZ"


def fsl_root_from_bin_dir(bin_dir: Path | str) -> Path:
    """``FSLDIR`` for either ``$FSLDIR/bin`` or ``share/fsl/bin``."""
    resolved = Path(bin_dir).expanduser().resolve()
    if (
        resolved.name == "bin"
        and resolved.parent.name == "fsl"
        and resolved.parent.parent.name == "share"
    ):
        return resolved.parent.parent.parent
    return resolved.parent


def _bin_dir_python(bin_dir) -> Optional[Path]:
    if bin_dir is None:
        return None
    for name in ("python3", "python"):
        candidate = Path(bin_dir).expanduser() / name
        if candidate.is_file():
            return candidate
    return None


def _discover_fsl_bin_dir() -> Optional[Path]:
    root = os.environ.get("FSLDIR")
    if root and (Path(root).expanduser() / "bin").is_dir():
        return Path(root).expanduser() / "bin"
    found = shutil.which("eddy") or shutil.which("eddy_cpu")
    return Path(found).parent if found else None


def shim_target_python(
    *,
    mrtrix_bin_dir=None,
    fsl_bin_dir=None,
    system: Optional[str] = None,
) -> Optional[Path]:
    """Optional Python interpreter for POSIX MRtrix/FSL wrapper shims."""
    system = (system or sys.platform).lower()
    if system in {"win32", "windows"}:
        return None
    if system in {"darwin", "macos"}:
        fsl_python = _bin_dir_python(fsl_bin_dir if fsl_bin_dir is not None else _discover_fsl_bin_dir())
        if fsl_python is not None:
            return fsl_python
        return Path(sys.executable) if Path(sys.executable).is_file() else None
    return next((found for found in (_bin_dir_python(path) for path in (mrtrix_bin_dir, fsl_bin_dir)) if found), None)


def python_shim_folder(target: Path | str, shim_root: Optional[Path | str] = None) -> Path:
    """Create (or refresh) a folder with ``python`` and ``python3`` shims forwarding to ``target``."""
    target = Path(target).expanduser().absolute()
    if shim_root is None:
        shim_root = Path(tempfile.gettempdir()) / "dspace-shims"
    folder = Path(shim_root) / hashlib.sha256(str(target).encode()).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    body = f"#!/bin/sh\n# DSpace python shim\nexec {shlex.quote(str(target))} \"$@\"\n"
    for name in ("python", "python3"):
        script = folder / name
        try:
            if script.is_file() and os.access(script, os.X_OK) and script.read_text(encoding="utf-8") == body:
                continue
        except OSError:
            pass
        handle, temporary = tempfile.mkstemp(prefix=name + ".", suffix=".tmp", dir=folder)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as output:
                output.write(body)
            os.chmod(temporary, 0o755)
            os.replace(temporary, script)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
    return folder


def managed_tool_environment(
    extra_env: Optional[Mapping[str, str]] = None,
    *,
    mrtrix_bin_dir: Optional[Path | str] = None,
    fsl_bin_dir: Optional[Path | str] = None,
    path_prepend: Optional[Iterable[Path | str]] = None,
    system: Optional[str] = None,
    shim_root: Optional[Path | str] = None,
) -> dict[str, str]:
    """Environment for MRtrix scripts and FSL binaries (with BLAS oversubscription guard)."""
    prepend: list[Path | str] = []
    target = shim_target_python(mrtrix_bin_dir=mrtrix_bin_dir, fsl_bin_dir=fsl_bin_dir, system=system)
    if target is not None:
        try:
            prepend.append(python_shim_folder(target, shim_root))
        except OSError as exc:
            logging.getLogger(__name__).warning("Managed python shim skipped (%s): %s", type(exc).__name__, exc)
    for directory in (mrtrix_bin_dir, fsl_bin_dir):
        if directory is not None:
            prepend.append(Path(directory).expanduser().resolve())
    prepend.extend(path_prepend or ())
    extra: dict[str, str] = {}
    if fsl_bin_dir is not None:
        extra["FSLDIR"] = fsl_root_from_bin_dir(fsl_bin_dir).as_posix()
        extra["FSLOUTPUTTYPE"] = FSL_OUTPUT_TYPE
        for blas_key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            extra.setdefault(blas_key, "1")
    extra.update({str(key): str(value) for key, value in (extra_env or {}).items() if value is not None})
    env = external_python_environment(extra, path_prepend=prepend)
    if sys.platform == "win32" and not env.get("HOME"):
        env["HOME"] = env.get("USERPROFILE") or str(Path.home())
    return env
