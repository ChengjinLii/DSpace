#!/usr/bin/env python3
"""Batch runner for standalone DSpace subject-root workflows."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.external_process import text_subprocess_kwargs
from shared.pipeline import RAW_INPUT_FILES, inspect_subject_directory, is_raw_subject_root
from shared.io_layout import subject_layout, normalize_run_name


@dataclass(frozen=True)
class BatchSubject:
    subject_id: str
    subject_root: Path
    source: str
    mode: str
    source_file: Path | None = None


@dataclass(frozen=True)
class SubjectRunResult:
    subject_id: str
    subject_root: Path
    command: list[str]
    returncode: int
    stdout_log: Path
    stderr_log: Path
    elapsed_seconds: float
    run_status: str = 'unknown'
    run_manifest_path: Path | None = None
    task_counts: dict[str, int] | None = None
    status_source: str = 'unavailable'
    manifest_error: str | None = None


def _parse_jobs(value: str) -> int:
    jobs = int(value)
    if jobs < 1:
        raise argparse.ArgumentTypeError("batch size/jobs must be at least 1")
    return jobs


def _unique_path_candidates(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        resolved = path.expanduser().resolve()
        if resolved not in seen:
            unique.append(resolved)
            seen.add(resolved)
    return unique


def _direct_raw_files(path: Path) -> bool:
    return path.is_dir() and all((path / filename).exists() for filename in RAW_INPUT_FILES.values())


def _arrange_subject_input(subject_dir: Path, mode: str, *, target_subject_root: Path | None = None) -> bool:
    dest_subject = target_subject_root if target_subject_root is not None else subject_dir
    if mode == "none" or is_raw_subject_root(subject_dir) or is_raw_subject_root(dest_subject) or not _direct_raw_files(subject_dir):
        return False
    input_dir = dest_subject / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    for filename in RAW_INPUT_FILES.values():
        source = subject_dir / filename
        target = input_dir / filename
        if target.exists():
            continue
        if mode == "copy":
            shutil.copy2(source, target)
        elif mode == "symlink":
            target.symlink_to(source)
        else:
            raise ValueError(f"Unsupported arrange mode: {mode}")
    return True


def _parse_subject_list(path: Path, batch_root: Path) -> list[Path]:
    candidates: list[Path] = []
    for raw_line in path.expanduser().read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        candidate = batch_root / Path(line).expanduser()
        if not candidate.exists():
            # Older lists can prefix a path with a label. Only interpret a
            # second field when the delimiter or the path is unambiguous.
            for separator in ("\t", ",", " "):
                label, delim, value = line.partition(separator)
                if not delim or not value.strip():
                    continue
                field = Path(value.strip()).expanduser()
                if (separator == "\t" or field.is_absolute() or label.strip() == field.name
                        or (len(field.parts) > 1 and (batch_root / field).exists())):
                    candidate = batch_root / field
                    break
        candidates.append(candidate)
    return candidates


BATCH_FOLDER_REASON = "no input in this subfolder; the input found is the Batch Folder itself"
BATCH_FOLDER_SELF_REASON = "this subfolder is the Batch Folder itself"
BATCH_FOLDER_ANCESTOR_REASON = "this subfolder points to a folder that contains the Batch Folder"


def _file_is_input(candidate: Path, first_inspected: dict) -> bool:
    """True when a file entry is input itself: a file whose first inspection (of the file, not a fallback) succeeded
    and that ``find_convertible_input`` or the DICOM check of ``inspect_subject_directory``'s file branch accepts.

    The file branch also returns the canonical root for any file in a canonical ``input/`` folder; such a file (for
    example ``input/notes.txt`` or ``input/extra.nrrd``) is read through its folder, so it is not input itself: a
    file whose parent folder is the ``input/`` folder of the root that inspection resolved for it is never input.
    """
    if not candidate.is_file() or first_inspected["mode"] == "missing":
        return False
    from shared.convertible_input import find_convertible_input
    from shared.dicom_input import _dicom_file

    resolved = candidate.resolve()
    inspected_root = first_inspected.get("subject_root") or first_inspected.get("subject_dir")
    if inspected_root is not None and resolved.parent == Path(inspected_root).expanduser().resolve() / "input":
        return False
    return find_convertible_input(resolved) is not None or _dicom_file(resolved)


def _batch_folder_reason(
    inspected: dict, candidate: Path, root: Path, *, from_subject_list: bool, file_is_input: bool = False
) -> str | None:
    """Batch scan: a subject never resolves to the Batch Folder (or a folder above it); return the skip reason.

    In scan (glob) mode an inspected root above the Batch Folder is rejected first, also for
    ``legacy_registered``. Exempt from the Batch Folder check: ``legacy_registered`` (legacy inputs stored in the
    Batch Folder itself); a file entry of ``--subject-list`` that is input itself (``file_is_input``); a
    subject-list entry that is the Batch Folder itself. In scan mode a candidate that is the Batch Folder itself (a
    symlink back to it, a recursive glob) gets no such exemption.
    """
    inspected_root = Path(inspected["subject_root"] or inspected["subject_dir"]).expanduser().resolve()
    if not from_subject_list and inspected_root in root.parents:
        return BATCH_FOLDER_ANCESTOR_REASON
    if inspected["mode"] == "legacy_registered" or file_is_input:
        return None
    if from_subject_list and candidate.resolve() == root:
        return None
    if inspected_root == root:
        return BATCH_FOLDER_REASON
    return None


def _inspect_with_fallbacks(
    inspect_dir: Path, subject_id: str, *, root: Path, target_subject_root: Path | None
) -> tuple[dict, dict]:
    """Read-only inspection in ``discover_subjects`` order: ``inspect_dir`` (``inspect_subject_directory`` also tries
    ``<inspect_dir>/<subject ID>``), then ``<output root>/<subject ID>`` (``target_subject_root``, only with an output
    root), then ``<Batch Folder>/<subject ID>``. Return (first inspection, final inspection)."""
    first = inspect_subject_directory(inspect_dir, subject_id)
    inspected = first
    if inspected["mode"] == "missing" and target_subject_root is not None:
        inspected = inspect_subject_directory(target_subject_root, subject_id)
    if inspected["mode"] == "missing":
        inspected = inspect_subject_directory(root, subject_id)
    return first, inspected


def _is_legacy_candidate(
    candidate: Path, subject_id: str, arrange_inputs: str, *, root: Path, target_subject_root: Path | None
) -> bool:
    """Read-only: True when the arrange step cannot write for the candidate (no arrange mode, or no raw files directly
    in it) and the inspection that follows, with its fallbacks, would give ``legacy_registered``."""
    if arrange_inputs != "none" and _direct_raw_files(candidate):
        return False
    _, inspected = _inspect_with_fallbacks(candidate, subject_id, root=root, target_subject_root=target_subject_root)
    return inspected["mode"] == "legacy_registered"


def _same_input_reason(subject: BatchSubject) -> str:
    return f"same input as subject {subject.subject_id}: {subject.subject_root}"


def discover_subjects(
    batch_root: Path,
    *,
    subject_glob: str = "*",
    subject_list: Path | None = None,
    arrange_inputs: str = "none",
    include_missing: bool = False,
    output_root: Path | None = None,
) -> tuple[list[BatchSubject], list[dict[str, str]]]:
    root = batch_root.expanduser().resolve()
    resolved_output_root = output_root.expanduser().resolve() if output_root is not None else None
    if not root.is_dir():
        raise FileNotFoundError(f"Batch root does not exist or is not a directory: {root}")

    if subject_list:
        candidates = _parse_subject_list(subject_list, root)
    else:
        candidates = [path for path in sorted(root.glob(subject_glob)) if path.is_dir()]
    candidates = _unique_path_candidates(candidates)

    source = "subject-list" if subject_list else "glob"
    subjects: list[BatchSubject] = []
    skipped: list[dict[str, str]] = []
    accepted: list[tuple[int, Path, object]] = []  # (index in subjects, candidate, duplicate key)
    nested_roots: list[BatchSubject] = []  # scan mode: accepted subjects that are not legacy_registered
    for candidate in candidates:
        subject_id = candidate.name
        reason = "missing required input/data.nii.gz, bvals, or bvecs"
        arranged = False
        inspected: dict = {"mode": "missing"}
        file_is_input = False
        pre_reason = None
        if not subject_list:  # scan mode: reject before the arrange step writes anything
            if candidate == root:
                pre_reason = BATCH_FOLDER_SELF_REASON
            elif candidate in root.parents:
                pre_reason = BATCH_FOLDER_ANCESTOR_REASON
            else:
                # A candidate inside the root of an accepted subject is part of that subject's input. A legacy
                # candidate is exempt (as in the post-pass) when the arrange step cannot write for it; the check is
                # read-only and uses the same classification as the inspection below.
                outers = [other for other in nested_roots if other.subject_root in candidate.parents]
                if outers and not _is_legacy_candidate(
                    candidate, subject_id, arrange_inputs, root=root,
                    target_subject_root=(resolved_output_root / subject_id) if resolved_output_root is not None else None,
                ):
                    pre_reason = _same_input_reason(min(outers, key=lambda other: len(other.subject_root.parts)))
        if pre_reason is not None:
            reason = pre_reason
        else:
            target_subject_root = (resolved_output_root / subject_id) if resolved_output_root is not None else candidate
            arranged = _arrange_subject_input(candidate, arrange_inputs, target_subject_root=target_subject_root)
            inspect_dir = target_subject_root if (arranged and resolved_output_root is not None) else candidate
            first_inspected, inspected = _inspect_with_fallbacks(
                inspect_dir, subject_id, root=root,
                target_subject_root=target_subject_root if resolved_output_root is not None else None,
            )
            file_is_input = _file_is_input(candidate, first_inspected)
            if inspected["mode"] != "missing":
                guard_reason = _batch_folder_reason(
                    inspected, candidate, root, from_subject_list=bool(subject_list), file_is_input=file_is_input
                )
                if guard_reason is not None:
                    inspected = {"mode": "missing"}
                    reason = guard_reason
        if inspected["mode"] == "missing":
            skipped.append({"path": candidate.as_posix(), "subject_id": subject_id, "reason": reason})
            if include_missing:
                subjects.append(BatchSubject(subject_id, candidate, source, "missing"))
            continue
        subject_root = Path(inspected["subject_root"] or inspected["subject_dir"]).expanduser().resolve()
        mode = str(inspected["mode"])
        if arranged:
            mode = f"{mode}+arranged"
        # NIfTI/NRRD files can be independent acquisitions. DICOM instances select their scanner folder.
        if inspected["mode"] == "legacy_registered":
            key: object = ("legacy", subject_root, subject_id)
        elif inspected["mode"] == "dicom":
            key = ("dicom", subject_root)
        elif file_is_input:
            key = ("file", candidate)
        else:
            key = ("root", subject_root)
        accepted.append((len(subjects), candidate, key))
        source_file = candidate if file_is_input and mode in {"nifti", "nrrd", "dicom"} else None
        subjects.append(BatchSubject(subject_id, subject_root, source, mode, source_file))
        if not subject_list and inspected["mode"] != "legacy_registered":
            nested_roots.append(subjects[-1])

    removed: set[int] = set()  # positions in ``accepted``
    dropped: set[int] = set()  # indexes in ``subjects``

    def skip(position: int, kept_subject: BatchSubject) -> None:
        index, candidate, _ = accepted[position]
        removed.add(position)
        skipped.append({
            "path": candidate.as_posix(),
            "subject_id": subjects[index].subject_id,
            "reason": _same_input_reason(kept_subject),
        })
        if include_missing:
            subjects[index] = BatchSubject(subjects[index].subject_id, candidate, source, "missing")
        else:
            dropped.add(index)

    by_key: dict[object, list[int]] = {}
    for position, (_, _, key) in enumerate(accepted):
        by_key.setdefault(key, []).append(position)
    for positions in by_key.values():
        if len(positions) < 2:
            continue
        kept = next(
            (pos for pos in positions if subjects[accepted[pos][0]].subject_id == subjects[accepted[pos][0]].subject_root.name),
            positions[0],
        )
        kept_subject = subjects[accepted[kept][0]]
        for pos in positions:
            if pos != kept:
                skip(pos, kept_subject)

    if not subject_list:
        # Scan mode: glob order puts parent paths first, not parent roots. A subject whose root lies inside the
        # root of another subject (both not legacy_registered) is part of that input; the outermost root wins.
        survivors = [
            (pos, subjects[index]) for pos, (index, _, key) in enumerate(accepted)
            if pos not in removed and key[0] != "legacy"
        ]
        for pos, subject in survivors:
            outers = [other for _, other in survivors if other.subject_root in subject.subject_root.parents]
            if outers:
                skip(pos, min(outers, key=lambda other: len(other.subject_root.parts)))
    return [subject for index, subject in enumerate(subjects) if index not in dropped], skipped


def build_subject_command(
    subject: BatchSubject,
    *,
    pipeline_script: Path,
    python_executable: Path,
    output_root: Path | None,
    run_name: str,
    execute: bool,
    forwarded_args: list[str],
) -> list[str]:
    command = [
        str(python_executable.expanduser()),
        str(pipeline_script.expanduser()),
        "--subject-root",
        (subject.source_file or subject.subject_root).as_posix(),
        "--subject-id",
        subject.subject_id,
        "--run-name",
        run_name,
    ]
    if output_root is not None:
        command.extend(["--output-root", (output_root.expanduser().resolve() / subject.subject_id / "outputs").as_posix()])
    if execute:
        command.append("--execute")
    command.extend(forwarded_args)
    return command


def _command_option(command: list[str], option: str, default: str) -> str:
    value = default
    for index, argument in enumerate(command):
        if argument.startswith(option + '='):
            value = argument.split('=', 1)[1]
        elif argument == option and index + 1 < len(command):
            value = command[index + 1]
    return value


def _manifest_identity(path: Path):
    try:
        stat = path.stat()
        return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    except OSError:
        return None


# H3: the GUI reads this process's stdout and a small progress file while a batch runs. Lines of several
# worker threads must not interleave, so every print goes through one lock.
_OUT_LOCK = threading.Lock()
_RELAY_PREFIXES = ("[Heartbeat]", "[Stall warning]")
PROGRESS_KIND = "slicerdsurfer_batch_progress"
_RELAY_POLL_SECONDS = 0.5


def _emit(line: str) -> None:
    with _OUT_LOCK:
        try:
            print(line, flush=True)
        except (OSError, ValueError):
            pass  # a closed stdout must not fail a batch that is still running


def relay_line(subject_id: str, line: str) -> str:
    """Format a subject's heartbeat or stall line for the batch output: ``[<id>] [Heartbeat] ...``."""
    return f"[{subject_id}] {line}"


def write_progress_file(path: Path | None, payload: dict[str, object]) -> None:
    """Write the batch progress file atomically. A write error never fails the batch (H3)."""
    if path is None:
        return
    try:
        path = path.expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        pass


class _LogTail:
    """Relay the ``[Heartbeat]`` and ``[Stall warning]`` lines of a subject's stdout log while it runs (H3).

    The subject process writes to a file, so the GUI would otherwise see nothing until the batch ends.
    A thread follows the file; ``stop`` reads what is left, so a short subject still relays its last lines.
    """

    def __init__(self, path: Path, subject_id: str, relay) -> None:
        self._path, self._subject_id, self._relay = path, subject_id, relay
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"batch-tail-{subject_id}", daemon=True)
        self._offset = 0
        self._partial = b""

    def start(self) -> "_LogTail":
        self._thread.start()
        return self

    def _drain(self) -> None:
        try:
            with self._path.open("rb") as handle:
                handle.seek(self._offset)
                chunk = handle.read()
        except OSError:
            return
        self._offset += len(chunk)
        data = self._partial + chunk
        *lines, self._partial = data.split(b"\n")
        for raw in lines:
            text = raw.decode("utf-8", errors="replace").rstrip("\r")
            if text.startswith(_RELAY_PREFIXES):
                try:
                    self._relay(self._subject_id, text)
                except Exception:
                    pass

    def _run(self) -> None:
        while not self._stop.wait(_RELAY_POLL_SECONDS):
            self._drain()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._drain()


def _emit_relayed(subject_id: str, line: str) -> None:
    _emit(relay_line(subject_id, line))


def _subject_log_stem(subject_id: str) -> str:
    """Return a collision-free log filename stem for ``subject_id``.

    Plain filesystem-safe IDs (ASCII/alphanumeric plus ``._-``) keep their exact
    stem (e.g. ``sub-01``). Any ID requiring sanitization (such as ``Alpha beta``
    vs ``Alpha_beta``) appends an 8-hex SHA-1 suffix of the raw subject ID so two
    distinct subjects never overwrite the same log file.
    """
    base = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in subject_id)
    if base and base not in {".", ".."} and base == subject_id:
        return base
    prefix = base if (base and base not in {".", ".."}) else "subject"
    digest = hashlib.sha1(subject_id.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


def _assign_subject_log_stems(subjects: list[BatchSubject]) -> dict[str, str]:
    """Assign unique (case-insensitive) log stems across a cohort batch."""
    provisional = {subject.subject_id: _subject_log_stem(subject.subject_id) for subject in subjects}
    by_folded: dict[str, list[str]] = {}
    for subject_id, stem in provisional.items():
        by_folded.setdefault(stem.casefold(), []).append(subject_id)
    assigned: dict[str, str] = {}
    used_folded: set[str] = set()
    for subject in subjects:
        sid = subject.subject_id
        stem = provisional[sid]
        if len(by_folded[stem.casefold()]) > 1 or stem.casefold() in used_folded:
            digest = hashlib.sha1(sid.encode("utf-8")).hexdigest()[:8]
            candidate = f"{stem}_{digest}"
            counter = 2
            while candidate.casefold() in used_folded:
                candidate = f"{stem}_{digest}_{counter}"
                counter += 1
            stem = candidate
        assigned[sid] = stem
        used_folded.add(stem.casefold())
    return assigned


def _run_subject(command: list[str], subject: BatchSubject, log_dir: Path, *, environment=None,
                 relay=_emit_relayed, parallel_subjects: int = 1, log_stem: str | None = None) -> SubjectRunResult:
    safe_id = log_stem or _subject_log_stem(subject.subject_id)
    stdout_log = log_dir / f"{safe_id}.stdout.log"
    stderr_log = log_dir / f"{safe_id}.stderr.log"
    output = _command_option(command, '--output-root', '')
    run_name = normalize_run_name(_command_option(command, '--run-name', 'Test1'))
    child_manifest = subject_layout(subject.subject_root, output_root=Path(output) if output else None).run_metadata / f'{run_name}_orchestration_manifest.json'
    old_identity = _manifest_identity(child_manifest)
    started = time.monotonic()
    # Stream independent logs so a long cohort does not retain every process's
    # output in the batch driver's memory, and logs are readable during a run.
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        with stdout_log.open("w", encoding="utf-8") as stdout, stderr_log.open("w", encoding="utf-8") as stderr:
            tail = _LogTail(stdout_log, subject.subject_id, relay).start() if relay is not None else None
            try:
                options = text_subprocess_kwargs()
                if environment is not None:
                    options['env'] = {**os.environ, **environment, 'SLICERDSPACE_COHORT_SUBJECT': subject.subject_id}
                # P-a: the child's heartbeat must not read growth of its own stdout log as stage progress.
                options['env'] = {**(options.get('env') or os.environ), 'SLICERDSPACE_HEARTBEAT_EXCLUDE': os.pathsep.join(
                    [item for item in (os.environ.get('SLICERDSPACE_HEARTBEAT_EXCLUDE'), str(stdout_log)) if item])}
                if parallel_subjects > 1:
                    # R3-N3: other subjects share the GPU, so the child skips the LE-3 free-memory check.
                    options['env']['SLICERDSPACE_PARALLEL_SUBJECTS'] = str(parallel_subjects)
                completed = subprocess.run(command, stdout=stdout, stderr=stderr, **options)
            except OSError as exc:
                stderr.write(f"Could not start subject process: {exc}\n")
                completed = subprocess.CompletedProcess(command, 127)
            finally:
                if tail is not None:
                    tail.stop()
    except OSError as exc:
        error = f"Could not write subject logs: {exc}"
        _emit(f"[Batch] {subject.subject_id}: {error}")
        return SubjectRunResult(
            subject_id=subject.subject_id, subject_root=subject.subject_root, command=command,
            returncode=1, stdout_log=stdout_log, stderr_log=stderr_log,
            elapsed_seconds=round(time.monotonic() - started, 3), run_status="failed",
            status_source="log_io_error", manifest_error=error,
        )
    process_elapsed_seconds = round(time.monotonic() - started, 3)
    task_counts = None
    manifest_error = None
    run_status = 'failed' if completed.returncode else 'unknown'
    status_source = 'process_exit_code'
    manifest_path = None
    try:
        if old_identity == _manifest_identity(child_manifest):
            raise ValueError('No fresh child orchestration manifest was written.')
        record = json.loads(child_manifest.read_text(encoding='utf-8'))
        if record.get('subject_id') != subject.subject_id or record.get('run_name') != run_name:
            raise ValueError('Child manifest subject/run identity does not match this batch entry.')
        terminal = {'completed', 'completed_with_blocks', 'failed', 'cancelled', 'planned'}
        if record.get('status') not in terminal:
            raise ValueError('Child manifest does not contain a terminal run status.')
        tasks = record.get('tasks')
        if not isinstance(tasks, list) or any(not isinstance(task, dict) or not isinstance(task.get('status'), str) for task in tasks):
            raise ValueError('Child manifest has invalid task records.')
        task_counts = {}
        for task in tasks:
            state = task['status']
            task_counts[state] = task_counts.get(state, 0) + 1
        run_status = record['status']
        if run_status == 'failed' or any(task_counts.get(state) for state in ('failed', 'partial_failed')):
            run_status = 'failed'
        elif run_status == 'cancelled' or task_counts.get('cancelled'):
            run_status = 'cancelled'
        elif any(task_counts.get(state) for state in ('running', 'pending', 'will_run')) or (
                '--execute' in command and (run_status == 'planned' or task_counts.get('planned'))):
            run_status = 'unknown'
        elif task_counts.get('blocked'):
            run_status = 'completed_with_blocks'
        if completed.returncode:
            run_status = 'cancelled' if run_status == 'cancelled' else 'failed'
        manifest_path = child_manifest
        status_source = 'child_manifest'
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        manifest_error = str(exc)
        # Custom runners may not implement our manifest contract. Keep that
        # distinction explicit instead of treating stale manifests as evidence.
        builtins = {(REPO_ROOT / 'shared/run_subject_pipeline_cli.py').resolve(), (REPO_ROOT / 'run_subject_pipeline.py').resolve()}
        if len(command) > 1 and Path(command[1]).resolve() not in builtins:
            run_status = 'failed' if completed.returncode else 'process_completed'
    return SubjectRunResult(
        subject_id=subject.subject_id,
        subject_root=subject.subject_root,
        command=command,
        returncode=completed.returncode,
        stdout_log=stdout_log,
        stderr_log=stderr_log,
        elapsed_seconds=process_elapsed_seconds,
        run_status=run_status,
        run_manifest_path=manifest_path,
        task_counts=task_counts,
        status_source=status_source,
        manifest_error=manifest_error,
    )


def _write_manifest(path: Path, payload: dict[str, object]) -> Path:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _resource_fraction(value):
    try:
        number = float(value[:-1]) / 100 if value.endswith('%') else float(value)
        if not 0 < number <= 1:
            raise ValueError()
        return number
    except ValueError:
        raise argparse.ArgumentTypeError('Use a fraction in (0,1], or a percentage such as 80%')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run standalone DSpace over a directory of subject roots. Unknown options are forwarded "
            "unchanged to every subject CLI, for example --all, --targets, --brain-mask-backend, "
            "--pnl-mask-python, --pnl-mask-script, --pnl-mask-model-dir, --pnl-mask-ants-bin-dir, "
            "--postprocess-freesurfer-home, or other external paths."
            " Microstructure defaults to DTI only; --microstructure-stages, --run-free-water, "
            "--run-noddi, --run-dki, --dki-fit-method, --dki-matlab-executable and --dki-mkcurve-root "
            "are forwarded unchanged."
        )
    )
    parser.add_argument("--batch-root", required=True, type=Path, help="Directory containing one subdirectory per subject.")
    parser.add_argument("--subject-glob", default="*", help="Glob used under --batch-root when --subject-list is omitted.")
    parser.add_argument("--subject-list", type=Path, help=(
        "Each line is a subject folder (absolute or relative to --batch-root) or a subject ID. "
        "A NIfTI or NRRD file path is also accepted. A DICOM instance selects its folder once. "
        "Spaces in names are preserved. "
        "An entry with no input of its own is looked up as <batch-root>/<entry name>. "
        "File inputs default to separate workspaces under <batch-root>/batch_outputs."))
    parser.add_argument('--subject-limit', type=_parse_jobs, help='Process the first N eligible subjects; default: all.')
    parser.add_argument("--output-root", type=Path, help="Batch output root. Each subject writes under <output-root>/<subject-id>/{input,preprocessed,cache,outputs}.")
    parser.add_argument("--run-name", default="Test1", help="Run name forwarded to each subject. Defaults to Test1.")
    parser.add_argument("--jobs", "--batch-size", dest="jobs", type=_parse_jobs,
                        help="Concurrent subjects; automatic in resource mode, otherwise 1.")
    parser.add_argument('--scheduler', choices=('subjects', 'resources', 'adaptive'), default='subjects',
                        help='adaptive adds CPU-first fair backfilling and resource feedback; resources keeps first-fit admission.')
    parser.add_argument('--resource-budget', type=_resource_fraction, default=.8,
                        help='Adaptive automatic CPU/RAM budget fraction (default: 80%%); explicit budgets override it.')
    parser.add_argument('--resource-history', type=Path, help='Adaptive resource profile file; defaults under batch output metadata.')
    parser.add_argument('--compute-profile', type=Path, help='Validated thread/worker calibration profile; applied only to selected automatic stages.')
    parser.add_argument('--autotune', action='store_true', help='Calibrate selected supported CPU models once before adaptive execution; reuse matching profiles.')
    parser.add_argument('--tuning-max-cpus', type=_parse_jobs, default=4, help='Bounded CPU ceiling per calibration candidate (default: 4).')
    parser.add_argument('--batch-cpus', type=_parse_jobs, help='Declared stage CPU budget; adaptive defaults to --resource-budget of available CPUs.')
    parser.add_argument('--batch-memory-gb', type=float, help='Declared RAM budget in GiB; adaptive uses --resource-budget, resources uses 70%% of available RAM.')
    parser.add_argument('--batch-stage-cpus', type=_parse_jobs, help='Override automatic per-stage CPU reservations.')
    parser.add_argument('--batch-stage-memory-gb', type=float, help='Override header/model-based stage RAM estimates in GiB.')
    parser.add_argument('--batch-gpu-slots', type=_parse_jobs, default=1,
                        help='Global GPU-capable stage slots, not GPU assignment or VRAM enforcement; default: 1.')
    parser.add_argument('--low-memory', action='store_true',
                        help='Adaptively clamp peak stage RAM reservations and chunk sizes for modest 8-16 GiB RAM machines.')
    parser.add_argument("--execute", action="store_true", help="Actually execute each subject. Omit for dry-run planning.")
    parser.add_argument(
        "--arrange-inputs",
        choices=("none", "symlink", "copy"),
        default="none",
        help="Optionally create subject/input from raw files placed directly in each subject directory.",
    )
    parser.add_argument("--include-missing", action="store_true", help="Include missing subjects in the manifest instead of only skipped.")
    parser.add_argument("--continue-on-error", action="store_true", help="Keep launching remaining subjects after failures. Otherwise, finish and record active subjects, then stop.")
    parser.add_argument('--allow-partial-success', action='store_true', help='Allow exit code 0 when child runs are blocked; the batch still records completed_with_blocks.')
    parser.add_argument("--manifest", type=Path, help="Batch manifest path. Defaults under output root or batch root.")
    parser.add_argument("--log-dir", type=Path, help="Per-subject stdout/stderr log directory.")
    parser.add_argument("--progress-file", type=Path,
                        help="Write a small JSON progress record here after each subject starts and finishes (read by the Slicer widget).")
    parser.add_argument(
        "--pipeline-script",
        type=Path,
        default=REPO_ROOT / "shared" / "run_subject_pipeline_cli.py",
        help="Subject-level CLI script to execute.",
    )
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable), help="Python executable for subject CLI.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, forwarded_args = parser.parse_known_args(argv)
    resource_mode = args.scheduler in ('resources', 'adaptive')
    if args.autotune and args.scheduler != 'adaptive':
        parser.error('--autotune requires --scheduler adaptive')
    if args.scheduler == 'resources':
        if int(_command_option(forwarded_args, '--max-parallel-models', '1')) != 1:
            parser.error('Resource scheduling currently requires --max-parallel-models 1 to avoid nested reservations')

    try:
        subjects, skipped = discover_subjects(
            args.batch_root,
            subject_glob=args.subject_glob,
            subject_list=args.subject_list,
            arrange_inputs=args.arrange_inputs,
            include_missing=args.include_missing,
            output_root=args.output_root.expanduser().resolve() if args.output_root else None,
        )
    except Exception as exc:
        parser.error(str(exc))
    for item in skipped:
        _emit(f"[Batch] Skipped {item['subject_id']}: {item['reason']}")

    ids: dict[Path, Path] = {}
    for subject in subjects:
        key = Path(subject.subject_id)
        source = subject.source_file or subject.subject_root
        if key in ids:
            parser.error(f"Duplicate subject ID {subject.subject_id!r}: {ids[key]} and {source}")
        ids[key] = source

    output_base = args.output_root.expanduser().resolve() if args.output_root else args.batch_root.expanduser().resolve() / "batch_outputs"
    batch_id = uuid4().hex[:12]
    manifest_path = args.manifest or output_base / "00_batch_metadata" / f"batch_{time.strftime('%Y%m%d_%H%M%S')}_{batch_id}.json"
    if args.log_dir:
        log_dir = args.log_dir.expanduser().resolve()
    else:
        log_dir = manifest_path.expanduser().resolve().parent / "logs" / batch_id

    runnable_subjects = [subject for subject in subjects if subject.mode != "missing"]
    if args.subject_limit is not None:
        selected = runnable_subjects[:args.subject_limit]
        skipped.extend(dict(subject_id=subject.subject_id, reason='subject limit')
                       for subject in runnable_subjects[args.subject_limit:])
        runnable_subjects = selected
    resource_plan = None
    if not resource_mode:
        # W2b rule 4 (T1 D1): preprocessing with no PE direction blocks the cohort at plan time (the resource modes
        # check inside plan_cohort).
        from shared.cohort_planning import cohort_phase_encoding_blocks, cohort_phase_encoding_message
        try:
            blocks = cohort_phase_encoding_blocks(
                runnable_subjects, forwarded_args, output_root=output_base if args.output_root else None)
        except (SystemExit, ValueError, ImportError):
            blocks = {}  # an unparsable option is reported by the subject command
        if blocks:
            parser.error(cohort_phase_encoding_message(blocks))
    if resource_mode:
        from shared.cohort_planning import plan_cohort
        try:
            resource_plan = plan_cohort(runnable_subjects, forwarded_args, jobs=args.jobs,
                cpu_budget=args.batch_cpus, memory_gb=args.batch_memory_gb,
                stage_cpus=args.batch_stage_cpus, stage_memory_gb=args.batch_stage_memory_gb,
                gpu_slots=args.batch_gpu_slots, adaptive=args.scheduler == 'adaptive',
                resource_fraction=args.resource_budget,
                history_path=args.resource_history or output_base / '00_batch_metadata/resource_history.json',
                tuning_profile=args.compute_profile, output_root=output_base if args.output_root else None,
                allow_low_memory=bool(args.low_memory))
        except (ValueError, ImportError) as exc:
            parser.error(str(exc))
        args.jobs = resource_plan['jobs']
        if args.autotune and args.execute:
            profile = args.compute_profile or output_base / '00_batch_metadata/compute_profile.json'
            supported = sorted(set(resource_plan['selected_stages']) & {'microstructure_dki', 'microstructure_mkcurve', 'wma'})
            if 'preprocessing' in resource_plan['selected_stages']:
                print('[Autotune] Calibration needs the final corrected DWI. Retaining declared settings; '
                      'calibrate the preprocessed inputs before the next batch.', flush=True)
                supported = []
            if supported:
                command = [str(args.python_executable), str(REPO_ROOT / 'scripts/autotune_batch.py'),
                    '--output', str(profile), '--stages', ','.join(supported),
                    '--max-cpus', str(min(args.tuning_max_cpus, resource_plan['cpu_budget'])),
                    '--cpu-budget', str(resource_plan['cpu_budget']), '--memory-gb', str(resource_plan['memory_gb']),
                    '--jobs', str(args.jobs)]
                for subject in runnable_subjects[:3]:
                    command += ['--subject-root', str(subject.source_file or subject.subject_root)]
                command += ['--', *forwarded_args]
                subprocess.run(command, check=True)
                resource_plan = plan_cohort(runnable_subjects, forwarded_args, jobs=args.jobs,
                    cpu_budget=resource_plan['cpu_budget'], memory_gb=resource_plan['memory_gb'],
                    stage_cpus=args.batch_stage_cpus, stage_memory_gb=args.batch_stage_memory_gb,
                    gpu_slots=args.batch_gpu_slots, adaptive=True, resource_fraction=args.resource_budget,
                    history_path=resource_plan['history_path'], tuning_profile=profile,
                    output_root=output_base if args.output_root else None,
                    allow_low_memory=bool(args.low_memory))
        print(f"[Batch] Resource plan: up to {args.jobs} subjects; "
              f"{resource_plan['cpu_budget']} CPU threads, {resource_plan['memory_gb']:.1f} GiB RAM; "
              f"{resource_plan['gpu_slots']} GPU-capable stage slot(s).", flush=True)
        if not _command_option(forwarded_args, '--max-parallel-models', ''):
            forwarded_args += ['--max-parallel-models', '1']
        if not _command_option(forwarded_args, '--microstructure-free-water-n-jobs', ''):
            forwarded_args += ['--microstructure-free-water-n-jobs', '1']
        # S1.3: in adaptive mode the thread count of each stage follows its own CPU reservation
        # (SLICERDSPACE_STAGE_CPUS), so the plan-wide default is not appended; the user's flags stay.
        if args.scheduler != 'adaptive':
            for flag in ('--surface-cpu-threads', '--mrtrix-nthreads', '--preprocessing-eddy-threads'):
                if not _command_option(forwarded_args, flag, ''):
                    forwarded_args += [flag, str(resource_plan['stage_cpus'])]
    else:
        args.jobs = args.jobs or 1
    subject_commands = [
        (
            subject,
            build_subject_command(
                subject,
                pipeline_script=args.pipeline_script,
                python_executable=args.python_executable,
                output_root=output_base if args.output_root or subject.source_file else None,
                run_name=args.run_name,
                execute=bool(args.execute),
                forwarded_args=[*forwarded_args, *(resource_plan or {}).get('subject_arguments', {}).get(subject.subject_id, [])],
            ),
        )
        for subject in runnable_subjects
    ]

    planned_commands = [command for _, command in subject_commands]

    result_payloads: list[dict[str, object]] = []
    schedule_dir, child_environment = None, None
    if resource_mode:
        from shared.cohort_schedule import create_schedule, ENV
        try:
            schedule_dir = create_schedule(manifest_path.parent / ('schedule_' + uuid4().hex),
                **{key: resource_plan[key] for key in ('cpu_budget', 'memory_gb', 'stage_cpus',
                       'stage_memory_gb', 'gpu_slots', 'subject_profiles')}, planning=resource_plan,
                policy=resource_plan['policy'], io_slots=resource_plan['io_slots'],
                history_path=resource_plan['history_path'] if args.scheduler == 'adaptive' and args.execute else None)
        except (ValueError, ImportError) as exc:
            parser.error(str(exc))
        child_environment = {ENV: str(schedule_dir), 'SLICERDSPACE_STAGE_CPUS': str(resource_plan['stage_cpus'])}
        child_environment.update({key: str(resource_plan['stage_cpus']) for key in (
            'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', 'MRTRIX_NTHREADS')})
        if args.scheduler == 'adaptive':
            # S1.3: a subject process starts with 1 BLAS/OpenMP thread, so an in-process pool cannot
            # exceed a 1-CPU reservation; each admitted stage sets its own count.
            child_environment.update({key: '1' for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})
    failures = 0
    started = time.time()
    total_subjects = len(subject_commands)
    progress_path = args.progress_file.expanduser().resolve() if args.progress_file else None
    started_ids: list[str] = []
    running_ids: set[str] = set()

    def write_progress(status: str = "running") -> None:
        # H3: one record the GUI polls; "results" holds the finished subjects only.
        write_progress_file(progress_path, {
            "kind": PROGRESS_KIND,
            "version": 1,
            "status": status,
            "total": total_subjects,
            "subjects": [subject.subject_id for subject, _command in subject_commands],
            "running": sorted(running_ids),
            "results": [{"subject_id": item["subject_id"], "returncode": item["returncode"], "status": item["status"],
                         "elapsed_seconds": item["elapsed_seconds"]} for item in result_payloads],
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })

    write_progress()
    if subject_commands:
        subject_log_stems = _assign_subject_log_stems([subject for subject, _command in subject_commands])
        pending_subjects = iter(subject_commands)
        parallel_subjects = min(args.jobs, len(subject_commands))
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
            future_to_subject: dict[concurrent.futures.Future[SubjectRunResult], BatchSubject] = {}

            def submit_next() -> bool:
                try:
                    subject, command = next(pending_subjects)
                except StopIteration:
                    return False
                kwargs = {'environment': child_environment} if child_environment is not None else {}
                if parallel_subjects > 1:
                    kwargs['parallel_subjects'] = parallel_subjects
                kwargs['log_stem'] = subject_log_stems[subject.subject_id]
                started_ids.append(subject.subject_id)
                running_ids.add(subject.subject_id)
                _emit(f"[Batch] start {subject.subject_id} ({len(started_ids)}/{total_subjects})")
                write_progress()
                future_to_subject[executor.submit(_run_subject, command, subject, log_dir, **kwargs)] = subject
                return True

            for _ in range(min(args.jobs, len(subject_commands))):
                submit_next()

            stop_submitting = False
            while future_to_subject:
                done, _pending = concurrent.futures.wait(
                    future_to_subject,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in done:
                    future_to_subject.pop(future)
                    result = future.result()
                    running_ids.discard(result.subject_id)
                    unsuccessful = result.run_status in {'failed', 'cancelled', 'unknown'} or (
                        result.run_status == 'completed_with_blocks' and not args.allow_partial_success)
                    if result.returncode != 0 or unsuccessful:
                        failures += 1
                        stop_submitting = not args.continue_on_error
                    result_payloads.append(
                        {
                            "subject_id": result.subject_id,
                            "subject_root": result.subject_root.as_posix(),
                            "returncode": result.returncode,
                            "elapsed_seconds": result.elapsed_seconds,
                            "command": result.command,
                            "stdout_log": result.stdout_log.as_posix(),
                            "stderr_log": result.stderr_log.as_posix(),
                            "status": result.run_status,
                            "status_source": result.status_source,
                            "run_manifest_path": result.run_manifest_path.as_posix() if result.run_manifest_path else None,
                            "task_counts": result.task_counts,
                            "manifest_error": result.manifest_error,
                        }
                    )
                    _emit(f"[Batch] done {result.subject_id} status={result.run_status} "
                          f"elapsed={int(result.elapsed_seconds)}s ({len(result_payloads)}/{total_subjects})")
                    write_progress()
                # Drain active processes after a failure so their outputs and
                # exit states remain in the batch record; stop only new launches.
                while not stop_submitting and len(future_to_subject) < args.jobs and submit_next():
                    pass

    write_progress("finished")
    subject_counts: dict[str, int] = {}
    task_counts: dict[str, int] = {}
    for item in result_payloads:
        state = str(item['status'])
        subject_counts[state] = subject_counts.get(state, 0) + 1
        for state, count in (item['task_counts'] or {}).items():
            task_counts[state] = task_counts.get(state, 0) + count
    batch_status = ('empty' if not result_payloads else 'failed' if subject_counts.get('failed') else
                    'cancelled' if subject_counts.get('cancelled') else 'incomplete' if subject_counts.get('unknown') else
                    'completed_with_blocks' if subject_counts.get('completed_with_blocks') else
                    'completed' if args.execute else 'planned')
    from shared.cohort_schedule import schedule_summary
    payload: dict[str, object] = {
        "kind": "slicerdsurfer_batch_run",
        "version": 2,
        "batch_root": args.batch_root.expanduser().resolve().as_posix(),
        "output_root": output_base.as_posix() if args.output_root else None,
        "run_name": args.run_name,
        "execute": bool(args.execute),
        "jobs": args.jobs,
        "scheduler": args.scheduler,
        "subject_limit": args.subject_limit,
        "resource_schedule": str(schedule_dir) if schedule_dir else None,
        "resource_plan": resource_plan,
        "resource_measurements": schedule_summary(schedule_dir) if schedule_dir else None,
        "forwarded_args": forwarded_args,
        "arrange_inputs": args.arrange_inputs,
        "subjects": [
            {
                "subject_id": subject.subject_id,
                "subject_root": subject.subject_root.as_posix(),
                "source": subject.source,
                "source_file": subject.source_file.as_posix() if subject.source_file else None,
                "mode": subject.mode,
            }
            for subject in subjects
        ],
        "skipped": skipped,
        "planned_commands": planned_commands,
        "results": sorted(result_payloads, key=lambda item: str(item["subject_id"])),
        "not_launched": [subject.subject_id for subject in runnable_subjects
                         if subject.subject_id not in {str(item["subject_id"]) for item in result_payloads}],
        "status": batch_status,
        "subject_status_counts": subject_counts,
        "task_status_counts": task_counts,
        "allow_partial_success": bool(args.allow_partial_success),
        "elapsed_seconds": round(time.time() - started, 3),
        "manifest_path": "",
    }
    written_manifest = _write_manifest(manifest_path, payload)
    payload["manifest_path"] = written_manifest.as_posix()
    _write_manifest(written_manifest, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    # Machine-readable line for callers (e.g. the Slicer widget's background
    # QProcess reader) that watch stdout for a manifest path: unlike the
    # single-subject pipeline CLI's manifest, this file is not named
    # "*_orchestration_manifest.json", so it needs an explicit marker.
    print(f"[Batch] manifest: {written_manifest.as_posix()}")
    print(written_manifest.as_posix(), file=sys.stderr)

    if failures:
        return 2
    if not runnable_subjects:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
