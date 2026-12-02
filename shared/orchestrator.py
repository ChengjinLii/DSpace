"""Lightweight subject-root product orchestrator with resume support.

This is intentionally small: it gives the Slicer UI one backend entrypoint for
target-product execution while leaving each product pipeline responsible for its
own scientific details and manifest/QC files.
"""

from __future__ import annotations

import contextvars
import json
import math
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from shared.io_layout import (
    ANATOMY_OUTPUT_NAME,
    LEGACY_ANATOMY_OUTPUT_NAME,
    archive_development_outputs,
    canonical_connectome_output_dir,
    connectome_stage_cache_dir,
    materialize_canonical_output_tree,
    normalize_run_name,
    publish_output_directory_flat,
    publish_output_file,
    subject_layout,
)
from shared.qc_text_summary import write_qc_text_summaries
from shared.validation import InputValidationConfig, validate_subject_inputs
from shared.environment import resolve_auto_torch_device
from shared.external_process import interpreter_path
from shared.model_assets import ModelAssetIntegrityError, ModelAssetOtherReleaseError, model_asset_path
from shared.output_contracts import outputs_readable, tractography_readable


SUPPORTED_TARGETS = {
    "validation",
    "preprocessing",
    "segmentation",
    "parcellation",
    "surface",
    "surface_postprocess",
    "microstructure",
    "microstructure_freewater",
    "microstructure_noddi",
    "microstructure_dki",
    "microstructure_ifw",
    "tractography",
    "bundles",
    "connectome",
    "saf",
    "wma",
    "tractcloud",
}

TRACTOGRAPHY_BACKENDS = {"csd_act", "ukf", "dti_det", "saf"}
BUNDLE_BACKENDS = {"wmql", "wma", "tractcloud"}
WMA_MIN_ANATOMICAL_TRACT_COUNT = 73
WMA_MIN_NONEMPTY_ANATOMICAL_TRACT_COUNT = 55

from shared.target_closure import TARGET_ORDER, expand_closure  # noqa: E402


@dataclass(frozen=True)
class ProductOrchestratorConfig:
    subject_id: str
    subject_root: Path
    targets: tuple[str, ...]
    output_root: Optional[Path] = None
    run_name: str = "csd_act"
    tractography_backend: str = "csd_act"
    ukf_parameters: dict[str, Any] = field(default_factory=dict)
    csd_act_parameters: dict[str, Any] = field(default_factory=dict)
    dti_parameters: dict[str, Any] = field(default_factory=dict)
    saf_parameters: dict[str, Any] = field(default_factory=dict)
    ukf_executable: Optional[Path] = None
    bundle_backend: str = "wmql"
    bundle_tractography_backend: Optional[str] = None
    # Batch 2 item 5: tractography source per bundle algorithm ({"wmql"|"wma"|"tractcloud": source}); a missing key is
    # "auto" (today's routing). Values: csd_act, ukf, dti_det; WMA also "all". See shared/bundle_sources.py.
    bundle_sources: dict = field(default_factory=dict)
    wmql_query_preset: str = "official"
    wmql_query_selection: tuple[str, ...] = ()
    wmql_atlas_mode: str = 'native'
    execute: bool = False
    # T-C5: tracking-variant children set this False; the aggregate manifest gets the one run record.
    write_run_record: bool = True
    resume: bool = True
    brain_mask_backend: str = "pnl_cnn"
    brain_mask_device: str = "auto"
    pnl_mask_python: Optional[Path] = None
    pnl_mask_script: Optional[Path] = None
    pnl_mask_model_dir: Optional[Path] = None
    pnl_mask_ants_bin_dir: Optional[Path] = None
    pnl_mask_route: str = "auto"
    preprocessing_force: bool = False
    preprocessing_dipy_run_gibbs: bool = True
    preprocessing_mrtrix_bin_dir: Optional[Path] = None
    preprocessing_fsl_bin_dir: Optional[Path] = None
    preprocessing_execution_backend: Optional[str] = None
    preprocessing_reverse_phase_b0: Optional[Path] = None
    preprocessing_phase_encoding_direction: Optional[str] = None
    preprocessing_readout_time: Optional[float] = None
    preprocessing_eddy_threads: Optional[int] = None
    preprocessing_eddy_second_level_model: Optional[str] = None
    preprocessing_stages: Optional[str] = None
    microstructure_fit_method: str = "wls"
    microstructure_run_free_water: bool = False
    microstructure_run_noddi: bool = False
    microstructure_run_dki: bool = False
    microstructure_run_ifw: bool = False
    microstructure_ifw_echo_time_ms: Optional[float] = None
    microstructure_ifw_t2_gm_ms: float = 95.0
    microstructure_ifw_t2_csf_ms: float = 1500.0
    max_parallel_models: int = 1
    microstructure_dki_fit_method: str = "MKCURVE"
    microstructure_dki_matlab_executable: Optional[Path] = None
    microstructure_dki_mkcurve_root: Optional[Path] = None
    microstructure_dki_execution: dict = field(default_factory=dict)
    microstructure_free_water_chunk_size: int = 2
    microstructure_free_water_engine: str = "serial"
    microstructure_free_water_n_jobs: Optional[int] = None
    microstructure_free_water_vox_per_chunk: Optional[int] = None
    microstructure_free_water_max_fraction_for_tissue: float = 0.7
    postprocess_native_dir: Optional[Path] = None
    postprocess_mri_dir: Optional[Path] = None
    postprocess_backend_root: Optional[Path] = None
    postprocess_mode: str = "whole"
    postprocess_python_bin: Optional[Path] = None
    postprocess_freesurfer_home: Optional[Path] = None
    postprocess_runtime: Optional[Path] = None
    postprocess_license_file: Optional[Path] = None
    postprocess_atlases: Optional[tuple[str, ...]] = None
    postprocess_force: bool = False
    atlas_t2: Optional[Path] = None
    surface_atlas_t2: Optional[Path] = None
    surface_python_bin: Optional[Path] = None
    surface_precision: str = 'fp32'
    surface_cpu_threads: Optional[int] = None  # None: stage CPU reservation, else 4
    surface_max_gpu_gib: float = 24.
    model_assets_dir: Optional[Path] = None
    ddseg_device: str = "auto"
    surface_device: str = "auto"
    select_streamlines: int = 1_000_000
    dti_min_length_mm: float = 10.0
    dti_max_length_mm: float = 250.0
    mrtrix_bin_dir: Optional[Path] = None
    # Off (None) by default: MRtrix3 keeps using its own default thread
    # count for tckgen/tcksift2. Pinning this does NOT by itself make
    # tckgen bit-reproducible -- see tractography/csd.py's CSDActConfig
    # .nthreads docstring and the "reproducibility_note" the CSD/ACT
    # manifest records for every run.
    mrtrix_nthreads: Optional[int] = None
    # MRtrix3 RNG seed (MRTRIX_RNG_SEED). When set, tckgen is pinned to
    # -nthreads 0 so the tractogram is bit-reproducible; None = unseeded.
    mrtrix_random_seed: Optional[int] = None
    # CSD/ACT seeding: "dynamic" (default, -seed_dynamic on the WM FOD) or
    # "gmwmi" (-seed_gmwmi on the 5tt2gmwmi interface).
    tractography_seeding: str = "dynamic"
    # World-space QC gate: minimum Dice between DDSeg WM and DDParcel WM.
    ddseg_min_wm_dice: float = 0.70
    # ACT anatomy must come from the CSD DWI unless this is set.
    allow_anatomy_space_mismatch: bool = False
    # Explicit exploratory fallback; the GUI retains complete DDSeg + DDParcel priors.
    allow_act_ddseg_only: bool = False
    tract_querier_root: Optional[Path] = None
    wmql_python_executable: Optional[Path] = None
    connectome_backend: str = "auto"
    connectome_compress_mrtrix_dense: Optional[bool] = None
    connectome_metrics: Optional[str] = None
    saf_fs_dir: Optional[Path] = None
    saf_pregenerated_tractogram: Optional[Path] = None
    saf_tckgen_options: str = ""
    saf_mrtrix_prefix: str = ""
    wma_input_tractography: Optional[Path] = None
    wma_atlas_dir: Optional[Path] = None
    wma_atlas: str = "org"
    wma_root: Optional[Path] = None
    wma_num_threads: Optional[int] = None
    wma_use_virtual_x: bool = False
    wma_export_diffusion_measures: bool = False
    fiber_tract_measurements_cli: Optional[Path] = None
    tractcloud_input_tractography: Optional[Path] = None
    tractcloud_root: Optional[Path] = None
    tractcloud_python_executable: Optional[Path] = None
    tractcloud_data_dir: Optional[Path] = None
    tractcloud_device: str = "auto"
    tractcloud_batch_size: int = 2048
    tractcloud_random_seed: int = 0
    preflight_blocked_targets: dict[str, str] = field(default_factory=dict)
    preflight_blocked_by_backend: dict[str, dict[str, str]] = field(default_factory=dict)
    # C3 provenance: target added by the prerequisite closure -> targets that required it.
    # Callers that already applied the closure (CLI, GUI) pass it here.
    target_required_by: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Targets the user explicitly skipped (CLI --skip-targets); the closure does not re-add them.
    excluded_targets: tuple[str, ...] = ()
    # Set once the closure was applied, so tracking variants do not expand again.
    closure_applied: bool = False
    # Rule 4 (T1 D1), decided once at the subject entry point before the tracking variants are dispatched (F3): None =
    # not decided yet, "" = no block, text = the block message for every DWI target of every variant.
    preprocessing_pe_block: Optional[str] = None
    # Algorithm added by the closure -> targets that required it; its variant runs only those targets.
    closure_algorithm_requesters: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ProductTaskRecord:
    name: str
    status: str
    reason: str = ""
    manifest_path: Optional[Path] = None
    qc_path: Optional[Path] = None
    outputs: dict[str, str | None] = field(default_factory=dict)
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    runtime_seconds: Optional[float] = None
    logs: tuple[str, ...] = ()
    # C8: "skipped_no_parcellation" when microstructure ran without a parcellation (no ROI statistics).
    regional_statistics: Optional[str] = None


@dataclass(frozen=True)
class RunPlanItem:
    target: str
    task_name: str
    status: str
    reason: str = ""
    reason_category: str = ""
    runnable: bool = False
    will_run: bool = False
    reused: bool = False
    inputs: dict[str, str | None] = field(default_factory=dict)
    outputs: dict[str, str | None] = field(default_factory=dict)
    dependencies: dict[str, str | None] = field(default_factory=dict)
    requested: bool = True
    required_by: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "target": self.target,
            "requested": self.requested,
            "required_by": list(self.required_by),
            "task_name": self.task_name,
            "status": self.status,
            "reason": self.reason,
            "reason_category": self.reason_category,
            "runnable": self.runnable,
            "will_run": self.will_run,
            "reused": self.reused,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "dependencies": self.dependencies,
        }


@dataclass(frozen=True)
class RunPlanResult:
    subject_id: str
    subject_root: Path
    output_root: Path
    run_name: str
    targets: tuple[str, ...]
    run_plan_path: Path
    items: tuple[RunPlanItem, ...]
    warnings: tuple[str, ...] = ()  # LE-4: advice that never blocks a run (for example a low free-disk estimate)

    @property
    def blocked_items(self) -> tuple[RunPlanItem, ...]:
        return tuple(item for item in self.items if item.status == "blocked")

    @property
    def will_run_items(self) -> tuple[RunPlanItem, ...]:
        return tuple(item for item in self.items if item.will_run)

    @property
    def skipped_items(self) -> tuple[RunPlanItem, ...]:
        return tuple(item for item in self.items if item.status == "skipped")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "slicerddsurfer_run_plan",
            "version": 1,
            "subject_id": self.subject_id,
            "subject_root": self.subject_root.as_posix(),
            "output_root": self.output_root.as_posix(),
            "run_name": self.run_name,
            "targets": list(self.targets),
            "summary": {
                "will_run": len(self.will_run_items),
                "skipped": len(self.skipped_items),
                "blocked": len(self.blocked_items),
            },
            "items": [item.to_dict() for item in self.items],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ProductOrchestratorResult:
    subject_id: str
    subject_root: Path
    run_manifest_path: Path
    tasks: tuple[ProductTaskRecord, ...]
    run_plan_path: Optional[Path] = None


_RUNNING_PREFIX = "[Orchestrator] Running "
# LE-6: the stage that started last and has not recorded a task yet; one value per context, so cohort threads do not mix.
_CURRENT_STAGE: contextvars.ContextVar[str] = contextvars.ContextVar("slicerdspace_current_stage", default="")
_FAILURE_RECORDED_EXC: contextvars.ContextVar[Optional[BaseException]] = contextvars.ContextVar(
    "slicerdspace_failure_recorded_exc", default=None
)


@dataclass
class _OrchestrationAttempt:
    run_id: str
    archived_records: dict[Path, dict[str, Path]] = field(default_factory=dict)


_ORCHESTRATION_ATTEMPT: contextvars.ContextVar[Optional[_OrchestrationAttempt]] = contextvars.ContextVar(
    "slicerdspace_orchestration_attempt", default=None
)


def _new_orchestration_attempt(run_name: str) -> _OrchestrationAttempt:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return _OrchestrationAttempt(f"{run_name}:{timestamp}:{uuid.uuid4().hex[:8]}")


_STAGE_LABEL_TARGETS = (  # log label prefix -> target id
    ("DWI preprocessing", "preprocessing"), ("DDSeg", "segmentation"), ("DDParcel", "parcellation"),
    ("DDSurfer surface", "surface"), ("DDSurfer postprocess", "surface_postprocess"),
    ("Microstructure DTI", "microstructure"), ("Microstructure Free Water", "microstructure_freewater"),
    ("Microstructure NODDI", "microstructure_noddi"), ("guarded Microstructure DKI", "microstructure_dki"),
    ("Microstructure iFW", "microstructure_ifw"), ("CSD/ACT", "tractography"), ("DTI tractography", "tractography"),
    ("WMQL bundles", "bundles"), ("SAF", "saf"), ("WMA", "wma"), ("TractCloud", "tractcloud"),
    ("connectome", "connectome"),
)


def _emit(message: str, log: Optional[Callable[[str], None]] = None) -> None:
    if message.startswith(_RUNNING_PREFIX):
        label = message[len(_RUNNING_PREFIX):]
        _CURRENT_STAGE.set(next((target for prefix, target in _STAGE_LABEL_TARGETS if label.startswith(prefix)), label))
    if log:
        log(message)


_MISSING_COMMAND_NAMES = (
    "mrconvert", "dwi2response", "dwi2fod", "mtnormalise", "tckgen", "tcksift2", "tckstats", "tckconvert",
    "tcksample", "tck2connectome", "tckedit", "dwi2mask", "dwifslpreproc", "dwiextract", "mrcat",
    "5ttgen", "5ttcheck", "5tt2gmwmi", "eddy", "topup", "flirt", "fnirt", "bet", "fslmaths", "applytopup",
)


def _missing_command_name(error: BaseException) -> str:
    """LE-6: the MRtrix/FSL command a stage could not start, or an empty string.

    Matches the real signals only: a FileNotFoundError whose ``filename`` is one of the commands (subprocess could
    not start it), "Missing command(s): [...]" (tractography/act.py) and "Missing native executable: X"
    (shared/native_runtimes.py). A path that merely contains a command name (".../eddy/", "eddy.nii.gz") does not match.
    """
    import re

    name_pattern = "|".join(re.escape(name) for name in _MISSING_COMMAND_NAMES)
    filename = getattr(error, "filename", None)
    if isinstance(error, FileNotFoundError) and filename:
        base = Path(str(filename).replace("\\", "/")).name
        stem = base[:-4] if base.lower().endswith((".exe", ".cmd", ".bat")) else base
        return stem if stem in _MISSING_COMMAND_NAMES else ""
    text = str(error)
    match = re.search(r"Missing command\(s\):[^\n]*?['\"]?(" + name_pattern + r")(?![\w.-])", text)
    match = match or re.search(r"Missing native executable: (" + name_pattern + r")(?![\w.-])", text)
    return match.group(1) if match else ""


def explain_stage_error(error: BaseException, output_root: Optional[Path] = None) -> str:
    """LE-6: a cause and fix sentence for a known stage error, or an empty string."""
    import errno
    import re

    text = str(error)
    lowered = text.lower()
    if isinstance(error, OSError) and getattr(error, "errno", None) == errno.ENOSPC or "no space left on device" in lowered:
        where = output_root.as_posix() if output_root is not None else "the output folder"
        return f"Output disk is full: free space on {where} and run again."
    if "out of memory" in lowered and ("cuda" in lowered or "gpu" in lowered or type(error).__name__ == "OutOfMemoryError"):
        return "The GPU ran out of memory. Free GPU memory or set the device to CPU, then run again."
    # Opus P2 (other-release message): a bundled file of another release has its own sentence ("damaged" is wrong
    # for it); the names stay as a fallback for a harness that reloads ``shared``.
    if isinstance(error, ModelAssetOtherReleaseError) or type(error).__name__ == "ModelAssetOtherReleaseError":
        return ("A bundled model file is from another release than this version of SlicerDSpace. "
                "Use 'Install models' to download the current files, then run again.")
    if isinstance(error, ModelAssetIntegrityError) or type(error).__name__ in {
            "ModelAssetIncompleteError", "ModelAssetIntegrityError"}:
        return "A model file is missing or damaged. Use 'Install models' to download it again."
    command = _missing_command_name(error)
    if command:
        return (
            f"The command '{command}' was not found. Use Environment > Prepare to install MRtrix/FSL, "
            "or set the tool folder in the settings."
        )
    if isinstance(error, FileNotFoundError):
        name = str(getattr(error, "filename", "") or text).lower()
        if re.search(r"\.(pt|pth|pkl|ckpt|onnx|safetensors)$", name) or "/weights" in name.replace("\\", "/"):
            return "A model file is missing. Use 'Install models' to download it, then run again."
    return ""


def stage_failure_text(stage: str, error: BaseException, output_root: Optional[Path] = None) -> str:
    """LE-6: 'Stage <name> failed: <cause and fix> (<original message>)'."""
    original = str(error) or type(error).__name__
    explanation = explain_stage_error(error, output_root)
    return f"Stage {stage} failed: {explanation} ({original})" if explanation else f"Stage {stage} failed: {original}"


def _start_task_timer(label: str, log: Optional[Callable[[str], None]] = None) -> float:
    started = time.monotonic()
    _emit(f"[Orchestrator] {label} started", log)
    return started


def _release_stage_memory() -> None:
    """Release dead Python/PyTorch buffers between heavy in-process stages to curb heap growth."""
    import gc

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_initialized():
            cuda.empty_cache()
    except Exception:
        pass
    try:
        mps = getattr(torch, "mps", None)
        if mps is not None and callable(getattr(mps, "empty_cache", None)):
            mps.empty_cache()
    except Exception:
        pass


def _finish_task_timer(label: str, started: float, log: Optional[Callable[[str], None]] = None) -> None:
    _emit(f"[Orchestrator] {label} completed in {time.monotonic() - started:0.1f}s", log)
    _release_stage_memory()


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _qc_completed(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        record = _read_json(path)
        checks = record.get("checks") or {}
        return (record.get("status") == "completed" and record.get("automatic_qc_passed") is not False
                and (not isinstance(checks, dict) or not any(value is False for value in checks.values())))
    except Exception:
        return False


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _wmql_complete(
    qc_path: Path,
    *,
    manifest_path: Optional[Path] = None,
    input_tractography: Optional[Path] = None,
    parcellation: Optional[Path] = None,
    query_preset: str = "official",
    query_selection: tuple[str, ...] = (),
    atlas_mode: str = 'native',
) -> bool:
    """Reuse frozen, readable extraction, retaining official coverage warnings as warnings."""

    try:
        from tractography.wmql import (summarize_wmql_outputs, _wmql_output_contract_error, WMQL_QC_VERSION,
                                       bundled_wmql_query_path, wmql_query_cache_current,
                                       canonical_wmql_selection, official_query_names, AUTHOR_ALIAS_SHA256)
        from tractography.wmql_protocol import CATALOG_PRESETS, preset_query_names
        import hashlib

        native_manifest_path = manifest_path or qc_path.with_name("wmql_manifest.json")
        manifest = _read_json(native_manifest_path)
        qc = _read_json(qc_path)
        if manifest.get('atlas_mode', 'native') != atlas_mode:
            return False
        if atlas_mode != 'native':
            from tractography.wmql_atlas import prepared_atlas_current
            if not prepared_atlas_current(
                manifest.get('atlas_preparation') or {},
                parcellation,
                search_dirs=(qc_path.parent, qc_path.parent.parent),
            ):
                return False
        official = query_preset == 'official'
        catalogue = query_preset in CATALOG_PRESETS
        if (qc.get('version') != WMQL_QC_VERSION or qc.get('status') != 'completed' or qc.get('error')
                or (catalogue and (not (qc.get('official_multibundle') if official else qc.get('coverage_report_mode'))
                                  or not qc.get('execution_passed')
                                  or not qc.get('output_integrity_passed')))
                or (not catalogue and qc.get('automatic_qc_passed') is not True)):
            return False
        selected = canonical_wmql_selection(query_selection, query_preset) if catalogue else tuple(query_selection)
        if catalogue and (manifest.get('query_preset', 'official') != query_preset
                          or tuple(manifest.get('query_selection', ())) != selected):
            return False
        bundled_query = bundled_wmql_query_path(query_preset)
        bundled_sha = hashlib.sha256(bundled_query.read_bytes()).hexdigest()
        if manifest.get('query_sha256') != bundled_sha:
            return False
        query = Path(manifest.get('query_path') or '')
        if query.is_file():
            if manifest.get('query_sha256') != hashlib.sha256(query.read_bytes()).hexdigest():
                return False
        elif not catalogue:
            return False
        if not wmql_query_cache_current(manifest, output_dir=qc_path.parent, query_preset=query_preset if catalogue else None):
            return False
        if catalogue and not any(Path(path).name == 'FreeSurfer.qry' and digest == AUTHOR_ALIAS_SHA256
                                for path, digest in manifest.get('query_dependencies', {}).items()):
            return False
        expected_dependencies = {
            key: path
            for key, path in {
                "input_tractography": input_tractography,
                "atlas": parcellation,
            }.items()
            if path is not None
        }
        if expected_dependencies and not _manifest_inputs_match(
            native_manifest_path,
            expected_dependencies,
            "dependencies",
        ):
            return False
        summary = summarize_wmql_outputs(qc_path.parent, manifest.get('subject_id'))
        requested = (selected or preset_query_names(query_preset)) if catalogue else tuple(manifest.get('query_selection') or ())
        expected_count = 1 if catalogue else max(1, len(requested))
        bundle_count = int(summary.get("bundle_count", 0) or 0)
        readable_count = int(summary.get("bundle_readable_count", 0) or 0)
        nonempty_count = int(summary.get("bundle_nonempty_count", 0) or 0)
        if bundle_count < expected_count:
            return False
        return readable_count == bundle_count and nonempty_count >= expected_count and _wmql_output_contract_error(
            summary, expected_count, requested, require_sampling=not catalogue) is None
    except (OSError, TypeError, ValueError):
        return False


def _connectome_complete(
    qc_path: Path,
    matrix_path: Path,
    nodes_path: Path,
    *,
    manifest_path: Optional[Path] = None,
    tractography: Optional[Path] = None,
    parcellation: Optional[Path] = None,
    sift2_weights: Optional[Path] = None,
    backend: Optional[str] = None,
    compress_mrtrix_dense: Optional[bool] = None,
    metric: str = "streamline_count",
) -> bool:
    """Return true only when QC counts and both connectome tables have data.

    With ``backend`` set (T-B2), the earlier run must also have used the backend and, for MRtrix, the
    compression that a run now would resolve. A manifest without ``backend_used`` is an older Python run.
    """

    if not _qc_completed(qc_path):
        return False
    try:
        qc = _read_json(qc_path)
        if backend is not None and not _connectome_choice_current(
            manifest_path or qc_path.with_name(qc_path.name.replace("_qc.json", "_manifest.json")),
            backend=backend,
            compress_mrtrix_dense=compress_mrtrix_dense,
            tractography=tractography,
            metric=metric,
        ):
            return False
        expected_dependencies = {
            key: path
            for key, path in {
                "tractography": tractography,
                "ddparcel_parcellation": parcellation,
                "sift2_weights": sift2_weights,
            }.items()
            if path is not None
        }
        if expected_dependencies and not _manifest_inputs_match(
            manifest_path or qc_path.with_name(qc_path.name.replace("_qc.json", "_manifest.json")),
            expected_dependencies,
            "dependencies",
        ):
            return False
        if int(qc.get("node_count", 0) or 0) <= 0 or int(qc.get("edge_count", 0) or 0) <= 0:
            return False
        if not _table_has_data_row(nodes_path, header_prefix="node_id\t"):
            return False
        return _table_has_data_row(matrix_path, header_prefix="source_node,target_node,")
    except (OSError, TypeError, ValueError):
        return False


def _connectome_choice_current(
    manifest_path: Path,
    *,
    backend: str,
    compress_mrtrix_dense: Optional[bool],
    tractography: Optional[Path],
    metric: str,
) -> bool:
    """True when the manifest records the backend and compression that a run now would resolve."""

    from connectome.pipeline import ConnectomeConfig, expected_connectome_choice

    try:
        expected_backend, expected_compress = expected_connectome_choice(
            ConnectomeConfig(
                subject_id="",
                tractography_path=Path(tractography) if tractography is not None else Path(""),
                parcellation_path=Path(""),
                metric=metric,
                backend=backend,
                compress_mrtrix_dense=compress_mrtrix_dense,
            )
        )
    except RuntimeError:
        return False  # the run would fail; do not reuse an earlier result as if it matched
    try:
        manifest = _read_json(manifest_path)
    except (OSError, TypeError, ValueError):
        return False
    recorded_backend = manifest.get("backend_used") or "python"  # no field: a run before the auto backend
    if recorded_backend != expected_backend:
        return False
    if expected_backend == "mrtrix":
        return bool(manifest.get("compress_mrtrix_dense")) == expected_compress
    return True


def _table_has_data_row(path: Path, *, header_prefix: str) -> bool:
    """Accept dense headerless matrices or require a row after a known header."""

    if not _nonempty_file(path):
        return False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            first = next((line.strip() for line in stream if line.strip()), "")
            if not first:
                return False
            if not first.lower().startswith(header_prefix.lower()):
                return True
            return any(line.strip() for line in stream)
    except OSError:
        return False


def _find_first_existing(candidates: list[Path]) -> Optional[Path]:
    return next((path for path in candidates if path.is_file()), None)


def _resolve_optional_path(path: Optional[Path]) -> Optional[Path]:
    return path.expanduser().resolve() if path is not None else None


def _optional_interpreter(path: Optional[Path]) -> Optional[Path]:
    return interpreter_path(path) if path is not None else None


def _resolved_device_for_execution(requested: str, *, execute: bool, target_will_run: bool) -> str:
    normalized = (requested or "auto").strip().lower() or "auto"
    if normalized not in {"", "auto"}:
        return resolve_auto_torch_device(normalized)
    if not target_will_run:
        return "not_resolved_target_not_run"
    if not execute:
        return "not_resolved_execute_false"
    return resolve_auto_torch_device(normalized)


def _resolved_tractcloud_device_for_execution(requested: str, *, execute: bool, target_will_run: bool) -> str:
    normalized = (requested or "auto").strip().lower() or "auto"
    if normalized not in {"", "auto"}:
        return normalized
    if not target_will_run:
        return "not_resolved_target_not_run"
    if not execute:
        return "not_resolved_execute_false"
    # Resolve inside TractCloud's selected Python, not the caller's runtime.
    return "auto"


def _normalize_bundle_backends(bundle_backend: str) -> tuple[str, ...]:
    value = (bundle_backend or "wmql").strip().lower()
    if value in {"", "default"}:
        value = "wmql"
    value = value.replace("+", ",").replace(";", ",")
    tokens: list[str] = []
    for token in (part.strip() for part in value.split(",")):
        if not token:
            continue
        if token == "all":
            tokens.extend(("wmql", "wma", "tractcloud"))
        elif token in {"none", "off", "skip"}:
            continue
        else:
            tokens.append(token)
    unknown = sorted(set(tokens) - BUNDLE_BACKENDS)
    if unknown:
        raise ValueError("bundle_backend must contain only: all, wmql, wma, tractcloud.")
    return tuple(dict.fromkeys(tokens))


def _primary_tractography_backend(config: ProductOrchestratorConfig) -> str:
    return "csd_act" if config.tractography_backend == "saf" else config.tractography_backend


def _recorded_bundle_sources(config: ProductOrchestratorConfig) -> dict:
    """Batch 2 item 5: the explicit bundle sources for the manifests (``{}`` means every source is ``auto``)."""

    from shared.bundle_sources import explicit_sources
    return explicit_sources(config.bundle_sources)


def _wma_on_selected_source(config: ProductOrchestratorConfig) -> bool:
    """Batch 2 item 5: WMA reads this run's own CSD/ACT or DTI tractogram because the user chose that WMA source.

    Only an explicit WMA source (``csd_act``, ``dti_det`` or ``all``) lifts the UKF-only rule, and only without a
    supplied WMA input file. With the default (``auto``) WMA keeps reading UKF and refuses other tractograms.
    """

    from shared.bundle_sources import explicit_sources
    source = explicit_sources(config.bundle_sources).get("wma")
    primary = _primary_tractography_backend(config)
    # R4 (fix S5): a SAF run is never a WMA source, also in single-backend dispatch.
    return (bool(source) and config.wma_input_tractography is None and primary != "ukf"
            and config.tractography_backend != "saf" and source in {"all", primary})


def _ukf_raw(config, inputs):
    from shared.pipeline import RawInputBundle
    return RawInputBundle(subject_root=config.subject_root, subject_id=config.subject_id,
        input_dir=inputs['dwi'].parent, dwi_path=inputs['dwi'], bval_path=inputs['bval'],
        bvec_path=inputs['bvec'], mask_path=inputs['mask'])


def _ukf_current(config, inputs, directory):
    from tractography.ukf import current
    return current(_ukf_raw(config, inputs), directory, config.ukf_parameters, config.ukf_executable)


def orchestrator_closure(
    targets: tuple[str, ...],
    *,
    tractography_backend: str = "csd_act",
    bundle_backend: str = "wmql",
    microstructure_run_free_water: bool = False,
    microstructure_run_noddi: bool = False,
    microstructure_run_dki: bool = False,
    microstructure_run_ifw: bool = False,
    microstructure_run_dti: bool = True,
    wma_source_explicit: bool = False,
    provided_tractography: tuple[str, ...] = (),
    excluded: tuple[str, ...] = (),
    bundle_sources: Optional[dict] = None,
):
    """Return the prerequisite closure (see ``shared.target_closure``) of the selected targets."""

    from shared.algorithm_selection import algorithms
    return expand_closure(
        targets,
        tractography_algorithms=algorithms(tractography_backend),
        bundle_backends=_normalize_bundle_backends(bundle_backend),
        microstructure_free_water=microstructure_run_free_water,
        microstructure_noddi=microstructure_run_noddi,
        microstructure_dki=microstructure_run_dki,
        microstructure_ifw=microstructure_run_ifw,
        microstructure_dti=microstructure_run_dti,
        wma_source_explicit=wma_source_explicit,
        provided_tractography=provided_tractography,
        excluded=excluded,
        bundle_sources=bundle_sources,
    )


def normalize_orchestrator_targets(
    targets: tuple[str, ...],
    *,
    tractography_backend: str = "csd_act",
    bundle_backend: str = "wmql",
    microstructure_run_free_water: bool = False,
    microstructure_run_noddi: bool = False,
    microstructure_run_dki: bool = False,
    microstructure_run_ifw: bool = False,
    wma_source_explicit: bool = False,
    provided_tractography: tuple[str, ...] = (),
    bundle_sources: Optional[dict] = None,
) -> tuple[str, ...]:
    """Expand product-level targets and add every prerequisite target (C1 closure)."""

    return orchestrator_closure(
        targets,
        tractography_backend=tractography_backend,
        bundle_backend=bundle_backend,
        microstructure_run_free_water=microstructure_run_free_water,
        microstructure_run_noddi=microstructure_run_noddi,
        microstructure_run_dki=microstructure_run_dki,
        microstructure_run_ifw=microstructure_run_ifw,
        wma_source_explicit=wma_source_explicit,
        provided_tractography=provided_tractography,
        bundle_sources=bundle_sources,
    ).targets


def _resolve_bundle_input_tractography(
    subject_root: Path,
    explicit_path: Optional[Path],
    *,
    output_root: Optional[Path] = None,
    run_name: Optional[str] = None,
    current_run_tractography: Optional[Path] = None,
    require_current_run: bool = False,
    allow_planned_current_run: bool = False,
) -> Optional[Path]:
    resolved_explicit = _resolve_optional_path(explicit_path)
    if resolved_explicit is not None:
        return resolved_explicit if resolved_explicit.is_file() else None
    layout = subject_layout(subject_root, output_root=output_root)
    candidates: list[Path] = []
    if run_name:
        current_run_candidates = [
            current_run_tractography.expanduser().resolve()
            if current_run_tractography is not None
            else layout.stage_cache(f"03_tractography/tractograms/{normalize_run_name(run_name)}/missing_csd_act_ifod2.vtk")
        ]
        current_run_input = next((path.resolve() for path in current_run_candidates if path.is_file()), None)
        if current_run_input is not None:
            return current_run_input
        if require_current_run:
            return current_run_candidates[0].resolve() if allow_planned_current_run else None
        candidates.extend(current_run_candidates)
    candidates.extend(sorted(layout.tractography.glob("**/*.vt*")))
    candidates.extend(sorted(layout.stage_cache("03_tractography").glob("**/*.vt*")))
    candidates.extend(sorted(subject_root.glob("tractography/**/*.vt*")) + sorted(subject_root.glob("tractography/*.vt*")))
    excluded_parts = {"saf", "short_association_fibers", "roi_tracking", "bundles", "wmql", "wma", "tractcloud", "tract_cloud_dl"}
    return next(
        (
            path.resolve()
            for path in candidates
            if path.suffix.lower() in {".vtk", ".vtp"}
            and path.is_file()
            and not excluded_parts.intersection(part.lower() for part in path.parts)
        ),
        None,
    )


def _resolve_wma_input_tractography(
    subject_root: Path,
    explicit_path: Optional[Path],
    *,
    output_root: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve an explicitly marked WMA-compatible whole-brain tractogram.

    ORG atlas clustering expects broad long-range white-matter coverage.  The
    CSD-ACT tractogram produced for connectome construction is therefore not
    reused implicitly.  Automatic discovery is deliberately limited to files
    whose names identify UKF or a dedicated WMA/ORG input; every other
    tractogram must be selected explicitly by the user.
    """

    resolved_explicit = _resolve_optional_path(explicit_path)
    if resolved_explicit is not None:
        return resolved_explicit if resolved_explicit.is_file() else None

    layout = subject_layout(subject_root, output_root=output_root)
    excluded_parts = {"saf", "short_association_fibers", "roi_tracking", "bundles", "wma", "wmql", "tractcloud", "tract_cloud_dl"}
    candidates = sorted(layout.tractography.glob("**/*.vtk"))
    candidates.extend(sorted(layout.tractography.glob("**/*.vtp")))
    candidates.extend(sorted(layout.tractography.glob("**/*.tck")))
    candidates.extend(sorted(layout.stage_cache("03_tractography").glob("**/*.vtk")))
    candidates.extend(sorted(layout.stage_cache("03_tractography").glob("**/*.vtp")))
    candidates.extend(sorted(layout.stage_cache("03_tractography").glob("**/*.tck")))
    legacy_tract = layout.outputs / "04_tractography"
    if legacy_tract.is_dir():
        candidates.extend(sorted(legacy_tract.glob("**/*.vtk")))
        candidates.extend(sorted(legacy_tract.glob("**/*.vtp")))
        candidates.extend(sorted(legacy_tract.glob("**/*.tck")))
    candidates.extend(sorted((subject_root / "tractography").glob("**/*.vtk")))
    candidates.extend(sorted((subject_root / "tractography").glob("**/*.vtp")))
    candidates.extend(sorted((subject_root / "tractography").glob("**/*.tck")))
    compatible_name_markers = ("ukf", "wma_input", "wma-input", "org_input", "org-input")
    for path in candidates:
        if not path.is_file():
            continue
        if excluded_parts.intersection(part.lower() for part in path.parts):
            continue
        if not any(marker in path.stem.lower() for marker in compatible_name_markers):
            continue
        return path.resolve()
    return None


def _resolve_mrtrix_command(command: str, bin_dir: Optional[Path]) -> Optional[Path]:
    candidate_dirs: list[Path] = []
    if bin_dir is not None:
        candidate_dirs.append(bin_dir.expanduser())
    for env_name in ("SLICERDSPACE_MRTRIX_BIN_DIR", "MRTRIX_BIN_DIR"):
        value = os.environ.get(env_name)
        if value:
            candidate_dirs.append(Path(value).expanduser())
    executable_names = (f"{command}.exe", command) if os.name == "nt" else (command,)
    for candidate_dir in candidate_dirs:
        for executable_name in executable_names:
            candidate = candidate_dir / executable_name
            if candidate.is_file():
                return candidate.resolve()
    resolved = shutil.which(command)
    return Path(resolved).resolve() if resolved else None


def _resolve_best_saf_pregenerated_tractogram(subject_root: Path, explicit_path: Optional[Path], output_root: Optional[Path] = None) -> Optional[Path]:
    resolved_explicit = _resolve_optional_path(explicit_path)
    if resolved_explicit is not None:
        return resolved_explicit if resolved_explicit.is_file() else None
    layout = subject_layout(subject_root, output_root=output_root)
    candidates = sorted(layout.stage_cache("03_tractography").glob("tractograms/csd_act*/**/*.tck"))
    candidates.extend(sorted(layout.anatomically_constrained_tractography.glob("*.tck")))
    candidates.extend(sorted(layout.tractography.glob("csd_act*/**/*.tck")))
    if not candidates:
        return None
    candidates = [path.resolve() for path in candidates if path.is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path.stat().st_size, path.as_posix()))


def _saf_output_dir(layout, run_name: str) -> Path:
    base = layout.stage_cache("03_tractography/saf")
    return base if run_name == "saf" else (base / run_name)


def _wma_output_dir(layout, run_name: str) -> Path:
    return layout.stage_cache("04_bundles/wma_org_atlas") / run_name


def _tractcloud_output_dir(layout, run_name: str) -> Path:
    return layout.stage_cache("04_bundles/tract_cloud_dl") / run_name


def _run_stage_dirs(layout, run_name: str, subject_root: Path, output_root: Optional[Path] = None) -> dict[str, Path]:
    def pick(stage: Path, legacy: Path) -> Path:
        if stage.is_dir():
            return stage
        if legacy.is_dir():
            return legacy
        return stage

    return {
        "csd_dir": pick(
            layout.stage_cache("03_tractography/csd" if run_name == "csd_act" else f"03_tractography/csd/{run_name}"),
            layout.outputs / "04_tractography" / ("csd" if run_name == "csd_act" else f"csd/{run_name}"),
        ),
        "tractogram_dir": pick(
            layout.stage_cache(f"03_tractography/tractograms/{run_name}"),
            layout.outputs / "04_tractography" / "tractograms" / run_name,
        ),
        "dti_tractogram_dir": pick(
            layout.stage_cache(f"03_tractography/dti_det/{run_name}"),
            layout.outputs / "04_tractography" / "tractograms" / "dti_det" / run_name,
        ),
        "wmql_dir": pick(
            layout.stage_cache(f"04_bundles/wmql/{run_name}"),
            layout.outputs / "04_tractography" / "bundles" / "wmql" / run_name,
        ),
        "saf_dir": pick(
            _saf_output_dir(layout, run_name),
            (layout.outputs / "04_tractography" / "saf") if run_name == "saf" else (layout.outputs / "04_tractography" / "saf" / run_name),
        ),
        "wma_dir": pick(
            _wma_output_dir(layout, run_name),
            layout.outputs / "04_tractography" / "bundles" / "wma_org_atlas" / run_name,
        ),
        "tractcloud_dir": pick(
            _tractcloud_output_dir(layout, run_name),
            layout.outputs / "04_tractography" / "bundles" / "tract_cloud_dl" / run_name,
        ),
        "connectome_dir": pick(
            connectome_stage_cache_dir(subject_root, run_name, "streamline_count", output_root=output_root),
            layout.outputs / "04_tractography" / "connectome" / normalize_run_name(run_name),
        ),
        "sift2_connectome_dir": pick(
            connectome_stage_cache_dir(subject_root, run_name, "sift2_weighted_streamline_count", output_root=output_root),
            layout.outputs / "04_tractography" / "connectome" / normalize_run_name(run_name) / "sift2_weighted_streamline_count",
        ),
        "ukf_dir": pick(
            layout.stage_cache(f"03_tractography/ukf/{run_name}"),
            layout.outputs / "04_tractography" / "tractograms" / "ukf" / run_name,
        ),
    }


def _try_dir_with_marker(primary: Path, legacy: Path, markers: tuple[str, ...]) -> Path:
    if any((primary / marker).exists() for marker in markers):
        return primary
    if any((legacy / marker).exists() for marker in markers):
        return legacy
    return primary


def _preproc_stage_dir(layout, subject_id: str) -> Path:
    stage = layout.stage_cache("00_preprocessing")
    for cand in (stage, layout.preproc, layout.preproc_legacy):
        if (cand / f"{subject_id}_preproc_manifest.json").is_file() or any(cand.glob("*_preproc_manifest.json")):
            return cand
    return stage


def _ddseg_stage_dir(layout) -> Path:
    legacy = layout.anatomy_input_dir("ddseg")
    if not hasattr(layout, "stage_cache"):
        return legacy
    return _try_dir_with_marker(
        layout.stage_cache("01_anatomical_priors/tissue_segmentation"),
        legacy,
        ("ddseg_qc.json", "SegmentationMap_GMWMCSF.nii.gz"),
    )


def _ddparcel_stage_dir(layout) -> Path:
    legacy = layout.anatomy_input_dir("ddparcel")
    if not hasattr(layout, "stage_cache"):
        return legacy
    return _try_dir_with_marker(
        layout.stage_cache("01_anatomical_priors/brain_parcellation"),
        legacy,
        ("ddparcel_qc.json",),
    )


def _ddsurfer_stage_dir(layout) -> Path:
    legacy = layout.anatomy_input_dir("ddsurfer")
    if not hasattr(layout, "stage_cache"):
        return legacy
    return _try_dir_with_marker(
        layout.stage_cache("01_anatomical_priors/cortical_surface"),
        legacy,
        ("surface_manifest.json", "surface_qc.json", "pred_results_SlicerDSpace"),
    )


def _ddsurfer_postprocess_stage_dir(layout) -> Path:
    legacy = layout.anatomy_input_dir("ddsurfer/postprocess")
    chosen = _try_dir_with_marker(
        layout.stage_cache("01_anatomical_priors/surface_morphometry/structural"),
        legacy,
        ("manifest.json", "qc.json"),
    )
    if (
        chosen == layout.stage_cache("01_anatomical_priors/surface_morphometry/structural")
        and not any((chosen / m).exists() for m in ("manifest.json", "qc.json"))
        and legacy != layout.surface_morphometry
        and legacy.is_dir()
    ):
        return legacy
    return chosen


def _microstructure_stage_dir(layout) -> Path:
    stage = layout.stage_cache("02_microstructure")
    for rel in ("manifest.json", "dti/dti_qc.json", "freewater/freewater_qc.json", "noddi/noddi_qc.json", "dki/dki_qc.json"):
        if (stage / rel).is_file():
            return stage
    for rel in ("manifest.json", "dti/dti_qc.json", "freewater/freewater_qc.json", "noddi/noddi_qc.json", "dki/dki_qc.json"):
        if (layout.microstructure / rel).is_file():
            return layout.microstructure
    return stage


def _publish_optional(src: Optional[Path], dest: Path) -> Optional[Path]:
    if src is None:
        return None
    cand = Path(src)
    if cand.is_file():
        return publish_output_file(cand, dest, replace=True)
    return None


def _publish_preprocessing_outputs(stage_outputs: dict[str, Path], layout, subject_id: str) -> dict[str, str]:
    targets = {
        "dwi": layout.preproc / f"{subject_id}_dwi_final.nii.gz",
        "bval": layout.preproc / f"{subject_id}_dwi_final.bval",
        "bvec": layout.preproc / f"{subject_id}_dwi_final.bvec",
        "mask": layout.preproc / f"{subject_id}_brain_mask_final.nii.gz",
    }
    published: dict[str, str] = {}
    for key, dest in targets.items():
        src = stage_outputs.get(key)
        if src is None:
            continue
        pub = _publish_optional(src, dest)
        published[key] = (pub or Path(src)).as_posix()
    return published


def _publish_segmentation_outputs(stage_outputs: dict[str, Path], layout) -> dict[str, str]:
    targets = {
        "segmentation": layout.tissue_segmentation / "SegmentationMap_GMWMCSF.nii.gz",
        "gm_probability": layout.tissue_segmentation / "ProbabilisticMap_GM.nii.gz",
        "wm_probability": layout.tissue_segmentation / "ProbabilisticMap_WM.nii.gz",
        "csf_probability": layout.tissue_segmentation / "ProbabilisticMap_CSF.nii.gz",
    }
    published: dict[str, str] = {}
    for key, dest in targets.items():
        src = stage_outputs.get(key)
        if src is None:
            continue
        pub = _publish_optional(src, dest)
        published[key] = (pub or Path(src)).as_posix()
    return published


def _publish_parcellation_outputs(stage_outputs: dict[str, Path], layout, subject_id: str) -> dict[str, str]:
    src = stage_outputs.get("wmparc")
    if src is None:
        return {}
    dest = layout.brain_parcellation / f"{subject_id}_parcellation.nii.gz"
    pub = _publish_optional(src, dest)
    published = {"wmparc": (pub or Path(src)).as_posix()}
    if pub is not None:
        published.update(_write_parcellation_label_tables(pub, subject_id))
    return published


def _write_parcellation_label_tables(label_path: Path, subject_id: str) -> dict[str, str]:
    """B2: the names and colours of the ids present, beside the unchanged label NIfTI. Never blocks a run.

    The tables are not in ``_parcellation_outputs`` or the receipts, so resume and completeness do not change.
    """

    ctbl = label_path.parent / f"{subject_id}_parcellation.ctbl"
    freesurfer = label_path.parent / f"{subject_id}_parcellation_lut.txt"
    try:
        label_time = label_path.stat().st_mtime_ns
        if all(path.is_file() and path.stat().st_mtime_ns >= label_time for path in (ctbl, freesurfer)):
            # Resume: current tables keep their stamp, so Slicer reuses the loaded colour node.
            return {"color_table": ctbl.as_posix(), "freesurfer_lut": freesurfer.as_posix()}
        from anatomy.parcellation.label_table import write_label_tables

        write_label_tables(label_path, ctbl, freesurfer)
    except Exception:  # an unreadable label file or a missing reader: the run keeps its NIfTI result
        return {}
    return {"color_table": ctbl.as_posix(), "freesurfer_lut": freesurfer.as_posix()}


def _publish_surface_outputs(stage_dir: Path, models: Iterable[Path] | dict[str, Path], layout, subject_id: str) -> dict[str, str]:
    native_dir = stage_dir / "pred_results_SlicerDSpace" / "native" / subject_id
    published: dict[str, str] = {}
    for key, obj_name in (
        ("white_lh", "lh.white.obj"),
        ("white_rh", "rh.white.obj"),
        ("pial_lh", "lh.pial.obj"),
        ("pial_rh", "rh.pial.obj"),
    ):
        obj_src = native_dir / obj_name
        if obj_src.is_file():
            published[key] = publish_output_file(obj_src, layout.cortical_surface / obj_name, replace=True).as_posix()
    if published:
        return published
    if isinstance(models, dict):
        for key, path in models.items():
            pub = _publish_optional(path, layout.cortical_surface / Path(path).name)
            published[key] = (pub or Path(path)).as_posix()
    else:
        for index, path in enumerate(models, start=1):
            pub = _publish_optional(path, layout.cortical_surface / Path(path).name)
            published[f"model_{index}"] = (pub or Path(path)).as_posix()
    return published


def _publish_surface_postprocess_outputs(
    stage_structural: Path,
    stage_stats: Path,
    layout,
    *,
    mode: str = "whole",
    atlases: Optional[tuple[str, ...] | list[str]] = ("aparc", "aparc.a2009s"),
) -> dict[str, str]:
    from anatomy.surface.postprocess_release import publish_surface_morphometry_deliverables

    hemis = ("lh",) if mode == "left" else ("rh",) if mode == "right" else ("lh", "rh")
    stats_dir = stage_stats / "stats" if (stage_stats / "stats").is_dir() else stage_stats
    published_files = publish_surface_morphometry_deliverables(
        fs_subject=stage_structural,
        dest_dir=layout.surface_morphometry,
        hemis=hemis,
        atlases=tuple(atlases or ("aparc", "aparc.a2009s")),
        stats_dir=stats_dir,
    )
    outputs = {name: path.as_posix() for name, path in published_files.items()}
    outputs["structural_root"] = stage_structural.as_posix()
    outputs["stats_root"] = stage_stats.as_posix()
    return outputs


def _publish_microstructure_dti_outputs(stage_outputs: dict[str, Any], layout, subject_id: str) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    map_names = {
        "fa": layout.diffusion_tensor / f"{subject_id}_FA.nii.gz",
        "md": layout.diffusion_tensor / f"{subject_id}_MD.nii.gz",
        "ad": layout.diffusion_tensor / f"{subject_id}_AD.nii.gz",
        "rd": layout.diffusion_tensor / f"{subject_id}_RD.nii.gz",
        "dec": layout.diffusion_tensor / f"{subject_id}_DEC.nrrd",
        "roi_stats_csv": layout.microstructure / f"{subject_id}_ROIWise-Microstructure.csv",
    }
    for key, value in stage_outputs.items():
        if key in {"qc", "manifest", "progress"} or value is None:
            continue
        src = Path(value)
        if key in map_names:
            pub = _publish_optional(src, map_names[key])
            result[key] = (pub or src).as_posix()
        else:
            result[key] = src.as_posix()
    return result


def _publish_microstructure_freewater_outputs(stage_outputs: dict[str, Any], layout, subject_id: str) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    map_names = {
        "fwf": layout.free_water / f"{subject_id}_FW.nii.gz",
        "fw_fa": layout.free_water / f"{subject_id}_fw_FA.nii.gz",
        "fw_md": layout.free_water / f"{subject_id}_fw_MD.nii.gz",
    }
    for key, value in stage_outputs.items():
        if key in {"manifest", "progress"} or value is None:
            continue
        src = Path(value)
        if key in map_names:
            pub = _publish_optional(src, map_names[key])
            result[key] = (pub or src).as_posix()
        else:
            result[key] = src.as_posix()
    return result


def _publish_microstructure_ifw_outputs(stage_outputs: dict[str, Any], layout, subject_id: str) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    map_names = {
        "ifw": layout.interstitial_free_water / f"{subject_id}_ifw.nii.gz",
        "roi_stats_csv": layout.interstitial_free_water / f"{subject_id}_ROIWise-iFW.csv",
    }
    for key, value in stage_outputs.items():
        if key in {"manifest", "record"} or value is None:
            continue
        src = Path(value)
        if key in map_names:
            pub = _publish_optional(src, map_names[key])
            result[key] = (pub or src).as_posix()
        else:
            result[key] = src.as_posix()
    return result


def _publish_microstructure_noddi_outputs(stage_outputs: dict[str, Any], layout, subject_id: str) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    map_names = {
        "noddi_ndi": layout.neurite_microstructure / f"{subject_id}_NDI.nii.gz",
        "noddi_odi": layout.neurite_microstructure / f"{subject_id}_ODI.nii.gz",
        "noddi_fwf": layout.neurite_microstructure / f"{subject_id}_IsoVF.nii.gz",
    }
    for key, value in stage_outputs.items():
        if key in {"manifest", "progress"} or value is None:
            continue
        src = Path(value)
        if key in map_names:
            pub = _publish_optional(src, map_names[key])
            result[key] = (pub or src).as_posix()
        else:
            result[key] = src.as_posix()
    return result


def _publish_microstructure_dki_outputs(stage_outputs: dict[str, Any], layout, subject_id: str) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    map_names = {
        metric: layout.diffusion_kurtosis / f"{subject_id}_{metric.upper()}.nii.gz"
        for metric in ("mk", "ak", "rk", "kfa", "mkt", "rtk")
    }
    for key, value in stage_outputs.items():
        if key in {"manifest", "progress"} or value is None:
            continue
        src = Path(value)
        if key in map_names:
            pub = _publish_optional(src, map_names[key])
            result[key] = (pub or src).as_posix()
        else:
            result[key] = src.as_posix()
    return result


def _publish_tractography_outputs(
    backend: str,
    stage_outputs: dict[str, Any],
    layout,
    subject_id: str,
) -> dict[str, str | None]:
    dest_dir_map = {
        "dti_det": (layout.single_tensor_tractography, f"{subject_id}_dti"),
        "ukf": (layout.multi_tensor_tractography, f"{subject_id}_ukf"),
        "csd_act": (layout.anatomically_constrained_tractography, f"{subject_id}_act"),
        "saf": (layout.short_association_fibers, f"{subject_id}_saf"),
    }
    dest_dir, stem = dest_dir_map[backend]
    published: dict[str, str | None] = {}
    for key, value in stage_outputs.items():
        if value is None:
            published[key] = None
            continue
        src = Path(value)
        ext = src.suffix.lower()
        if key in {"tractogram", "tractogram_trk", "tractogram_vtk", "streamlines_path", "saf_tractogram", "saf_vtk_path"} and ext in {".tck", ".trk", ".vtk", ".vtp"}:
            pub = _publish_optional(src, dest_dir / f"{stem}{ext}")
            published[key] = (pub or src).as_posix()
        else:
            published[key] = src.as_posix()
    return published


def _publish_dti_vtk_to_task(
    tasks: list[ProductTaskRecord],
    vtk_path: Path,
    layout,
    subject_id: str,
) -> None:
    """Publish a newly converted DTI-det VTK tractogram and attach it to the DTI task record."""
    if not vtk_path.is_file():
        return
    published = _publish_tractography_outputs("dti_det", {"tractogram_vtk": vtk_path}, layout, subject_id)
    published_vtk = published.get("tractogram_vtk")
    if not published_vtk:
        return
    for index, task in enumerate(tasks):
        if task.name == "tractography.dti_det" and task.status in {"completed", "skipped"}:
            updated_outputs = dict(task.outputs or {})
            updated_outputs["tractogram_vtk"] = published_vtk
            tasks[index] = replace(task, outputs=updated_outputs)


# Batch 2 item 5: the subfolder of a bundle product for a user-supplied tractogram file.
SUPPLIED_BUNDLE_SOURCE = "supplied"


def _bundle_publish_backend(config: ProductOrchestratorConfig) -> str:
    """The tracking backend id of this (child) run, used as the published bundle subfolder name.

    A SAF child keeps ``saf`` (its bundles come from the SAF child's own CSD/ACT tracking), so it does not overwrite
    the ``csd_act`` child's files.
    """

    backend = str(config.tractography_backend or "").strip().lower()
    if backend and "," not in backend:
        return backend
    return _primary_tractography_backend(config)


def _same_file_path(first: Optional[Path], second: Optional[Path]) -> bool:
    if first is None or second is None:
        return False
    try:
        return Path(first).expanduser().resolve() == Path(second).expanduser().resolve()
    except OSError:
        return False


def _publish_bundles_outputs(backend: str, stage_dir: Path, layout, raw_outputs: Optional[dict[str, str | None]] = None,
                             *, source: str) -> dict[str, str | None]:
    """Publish one bundle product into ``outputs/04_bundles/<product>/<source>/``.

    ``source`` is the tracking backend id that produced the input tractogram, or ``supplied`` for a user file. Each
    tracking variant therefore keeps its own files (batch 2 item 5: the flat folder let a later variant overwrite them).
    """

    outputs: dict[str, str | None] = dict(raw_outputs or {})
    folder = str(source or "").strip() or SUPPLIED_BUNDLE_SOURCE
    if backend == "wmql":
        destination = layout.query_bundle_extraction / folder
        published = publish_output_directory_flat(stage_dir, destination, suffixes=(".trk",))
        if published:
            outputs["output_dir"] = destination.as_posix()
            outputs["bundle_count"] = str(len(published))
    elif backend == "wma":
        destination = layout.fiber_clustering / folder
        anat_dir = next((cand for cand in sorted(stage_dir.rglob("AnatomicalTracts")) if cand.is_dir()), None)
        published = publish_output_directory_flat(anat_dir or stage_dir, destination, suffixes=(".vtp",), recursive=anat_dir is None)
        meas = next((cand for cand in sorted(stage_dir.rglob("*measurements*.csv")) if cand.is_file()), None)
        if meas is not None:
            publish_output_file(meas, destination / "bundle_measurements.csv", replace=True)
        if published:
            outputs["output_dir"] = destination.as_posix()
    elif backend == "tractcloud":
        destination = layout.bundle_identification / folder
        published = publish_output_directory_flat(stage_dir, destination, suffixes=(".vtp",), recursive=True)
        if published:
            outputs["output_dir"] = destination.as_posix()
            outputs["bundle_count"] = str(len(published))
    return outputs


def _publish_connectome_outputs(
    metric: str,
    stage_outputs: dict[str, Any],
    layout,
    subject_id: str,
    *,
    source: str,
) -> dict[str, str | None]:
    """Publish one connectome metric into ``outputs/05_connectome/<source>/`` (file names unchanged).

    ``source`` is the tracking backend id of this (child) run, the same id the bundle folders use
    (``_bundle_publish_backend``). Each tracking variant therefore keeps its own matrix, nodes and node parcellation
    (batch 2: the flat folder let a later variant overwrite them). The connectome has no user-supplied tractogram.
    """

    folder_name = str(source or "").strip()
    if not folder_name:
        raise ValueError("_publish_connectome_outputs needs the tracking source id (for example csd_act).")
    folder = layout.connectome / folder_name
    short_metric = "sift2_weighted" if metric.startswith("sift2_weighted") else metric
    updated: dict[str, str | None] = {}
    for key, value in stage_outputs.items():
        if value is None:
            updated[key] = None
            continue
        src = Path(value)
        if key in {"matrix_path", "matrix"}:
            pub = _publish_optional(src, folder / f"{subject_id}_{short_metric}.csv")
            updated[key] = (pub or src).as_posix()
        elif key in {"nodes_path", "nodes"}:
            pub = _publish_optional(src, folder / f"{subject_id}_nodes.tsv")
            updated[key] = (pub or src).as_posix()
        elif key in {"node_parcellation_path", "node_parcellation"}:
            pub = _publish_optional(src, folder / f"{subject_id}_node_parcellation.nii.gz")
            updated[key] = (pub or src).as_posix()
        else:
            updated[key] = src.as_posix()
    return updated


def _wma_anatomical_tract_count(output_dir: Path) -> int:
    return len(list(output_dir.glob("**/AnatomicalTracts/*.vtp"))) if output_dir.is_dir() else 0


def _wma_output_summary(output_dir: Path) -> dict[str, Any]:
    qc_path = output_dir / "wma_org_atlas_qc.json"
    if not qc_path.is_file():
        return {}
    try:
        qc = _read_json(qc_path)
    except Exception:
        return {}
    summary = qc.get("output_summary")
    return dict(summary) if isinstance(summary, dict) else {}


def _wma_complete(
    output_dir: Path,
    *,
    input_tractography: Optional[Path] = None,
    atlas_dir: Optional[Path] = None,
    atlas_family: str = "org",
    wma_root: Optional[Path] = None,
    export_diffusion_measures: bool = False,
) -> bool:
    if input_tractography is None:
        return False
    qc_path = output_dir / "wma_org_atlas_qc.json"
    manifest_path = output_dir / "wma_org_atlas_manifest.json"
    if not _qc_completed(qc_path):
        return False
    try:
        from tractography.wma import resolve_wma_execution_backend, summarize_wma_outputs, _wma_output_contract_error
        from shared.bundle_qc import bundle_record_error

        if bundle_record_error('bundles.wma', _read_json(qc_path)):
            return False

        manifest = _read_json(manifest_path)
        # A rerun rewrites the manifest ("running", new dependencies) at its start and the QC only
        # at its end. A rerun killed in between leaves the previous run's QC next to the new
        # manifest, so the QC alone does not prove that this manifest's run completed.
        if manifest.get("status") != "completed" or manifest.get("executed") is not True:
            return False
        if manifest.get("atlas_family", "org") != atlas_family:
            return False
        execution_backend = resolve_wma_execution_backend(
            wma_root, atlas_family=atlas_family, export_diffusion_measures=export_diffusion_measures,
        )
        if manifest.get("execution_backend", "legacy") != execution_backend:
            return False
        if input_tractography is not None and not _manifest_inputs_match(
            manifest_path,
            {"input_tractography": input_tractography},
            "dependencies",
        ):
            return False
        if atlas_dir is not None:
            from tractography.wma import inspect_wma_org_atlas

            if not Path(atlas_dir).is_dir() or not inspect_wma_org_atlas(atlas_dir, atlas_family)["available"]:
                return False
        from shared.cache_reuse import resolve_relocated_file

        prepared_candidates = [output_dir / "input", output_dir]
        if input_tractography is not None:
            prepared_candidates.append(Path(input_tractography).parent)
        prepared_input = resolve_relocated_file(
            manifest.get("prepared_input_tractography") or "",
            prepared_candidates,
        )
        if prepared_input is None or not prepared_input.is_file():
            return False
        summary = summarize_wma_outputs(
            output_dir, prepared_input, registration_mode=manifest.get("registration_mode", "rig"),
        )
        if atlas_family != "org":
            from tractography.wma import inspect_wma_org_atlas
            if atlas_dir is None:
                return False
            atlas_status = inspect_wma_org_atlas(atlas_dir, atlas_family)
            if not atlas_status["available"]:
                return False
            summary["atlas_contract"] = atlas_status["output_contract"]
    except Exception:
        return False
    return (_wma_output_contract_error(summary) is None
            and summary.get('tract_sampling', {}).get('all_tract_sampling_passed') is True)


def _tractcloud_model_inputs_match(recorded: object, expected: object) -> bool:
    if not isinstance(recorded, dict) or not isinstance(expected, dict):
        return False
    if set(recorded.keys()) != set(expected.keys()):
        return False
    for key, exp_info in expected.items():
        rec_info = recorded.get(key)
        if not isinstance(rec_info, dict) or not isinstance(exp_info, dict):
            return False
        if bool(rec_info.get("exists")) != bool(exp_info.get("exists")):
            return False
        if exp_info.get("exists"):
            if rec_info.get("size") != exp_info.get("size"):
                return False
            if rec_info.get("sha256") != exp_info.get("sha256"):
                return False
    return True


def _tractcloud_complete(
    output_dir: Path,
    *,
    input_tractography: Optional[Path] = None,
    random_seed: int = 0,
    config: Optional[ProductOrchestratorConfig] = None,
) -> bool:
    qc_path = output_dir / "tractcloud_qc.json"
    manifest_path = output_dir / "tractcloud_manifest.json"
    if not _qc_completed(qc_path):
        return False
    if input_tractography is None:
        return False
    try:
        from tractography.tractcloud import summarize_tractcloud_outputs, ADAPTER_REVISION, model_input_signature
        from shared.bundle_qc import bundle_record_error

        if bundle_record_error('bundles.tractcloud', _read_json(qc_path)):
            return False

        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('status') != 'completed' or manifest.get('executed') is not True:
            return False
        if manifest.get('random_seed') != random_seed:
            return False
        if manifest.get('adapter_revision') != ADAPTER_REVISION:
            return False
        if config is not None:
            # Exclude execution/install-path knobs (batch_size, device, tractcloud_root);
            # keep strict content verification of model weights & reference templates.
            recorded_models = manifest.get('dependencies', {}).get('model_inputs')
            expected_models = model_input_signature(config.tractcloud_data_dir)
            if not _tractcloud_model_inputs_match(recorded_models, expected_models):
                return False

        if input_tractography is not None and not _manifest_inputs_match(
            manifest_path,
            {"input_tractography": input_tractography},
            "dependencies",
        ):
            return False
        summary = summarize_tractcloud_outputs(output_dir)
        count = int(summary.get("bundle_count", 0) or 0)
        return (
            count > 0
            and int(summary.get("bundle_readable_count", 0) or 0) == count
            and int(summary.get("bundle_nonempty_count", 0) or 0) == count
            and int(summary.get("assigned_streamline_count", 0) or 0) > 0
        )
    except Exception:
        return False


def _effective_csd_act_options(config: ProductOrchestratorConfig) -> dict[str, Any]:
    """Resolve effective CSD/ACT config options; empty ``csd_act_parameters`` keeps exact defaults."""

    from shared.tractography_params import parse_csd_act_overrides

    overrides = parse_csd_act_overrides(config.csd_act_parameters) if config.csd_act_parameters else {}
    return {
        "algorithm": overrides.get("algorithm", "iFOD2"),
        "select_streamlines": overrides.get("select_streamlines", config.select_streamlines),
        "seeding": overrides.get("seeding", config.tractography_seeding),
        "min_length_mm": overrides.get("min_length_mm", config.dti_min_length_mm),
        "max_length_mm": overrides.get("max_length_mm", config.dti_max_length_mm),
        "step_size_mm": overrides.get("step_size_mm", None),
        "cutoff": overrides.get("cutoff", None),
        "use_sift2": overrides.get("use_sift2", True),
        "random_seed": overrides["random_seed"] if "random_seed" in overrides else config.mrtrix_random_seed,
    }


def _effective_dti_tracking_options(config: ProductOrchestratorConfig) -> dict[str, Any]:
    """Resolve effective DTI tracking options; empty ``dti_parameters`` keeps exact defaults."""

    from shared.tractography_params import dti_backend_fit_method, parse_dti_overrides

    overrides = parse_dti_overrides(config.dti_parameters) if config.dti_parameters else {}
    fit_method = (
        dti_backend_fit_method(overrides["fit_method"])
        if "fit_method" in overrides
        else config.microstructure_fit_method
    )
    return {
        "fit_method": fit_method,
        "step_size_mm": overrides.get("step_size_mm", 0.5),
        "max_angle_deg": overrides.get("max_angle_deg", 30.0),
        "seed_density": overrides.get("seed_density", 1),
        "min_fa": overrides.get("min_fa", 0.2),
        "min_length_mm": overrides.get("min_length_mm", config.dti_min_length_mm),
        "max_length_mm": overrides.get("max_length_mm", config.dti_max_length_mm),
        "random_seed": overrides.get("random_seed", 12345),
    }


def _effective_saf_options(config: ProductOrchestratorConfig) -> dict[str, Any]:
    """Resolve effective SAF options; empty ``saf_parameters`` keeps exact legacy orchestrator defaults."""

    from shared.tractography_params import parse_saf_overrides

    overrides = parse_saf_overrides(config.saf_parameters) if config.saf_parameters else {}
    return {
        "select_streamlines": overrides.get("select_streamlines", 1_000_000),
        "maxlen": overrides.get("maxlen", 40.0),
        "notrunc": overrides.get("notrunc", False),
        "fast_intersection": overrides.get("fast_intersection", True),
        "gwg_hard": overrides.get("gwg_hard", False),
        "pialfilter": overrides.get("pialfilter", False),
        "random_seed": overrides.get("random_seed", 12345),
    }


def _saf_parameters_current(config: ProductOrchestratorConfig, manifest_path: Path) -> bool:
    if not config.saf_parameters:
        return True
    try:
        params = _read_json(manifest_path).get("parameters") or {}
        saf_opts = _effective_saf_options(config)
        tckgen_opts = str(params.get("tckgen_options") or "")
        select_ok = (
            config.saf_pregenerated_tractogram is not None
            or bool(config.saf_tckgen_options.strip())
            or f"-select {saf_opts['select_streamlines']}" in tckgen_opts
        )
        return (
            select_ok
            and params.get("maxlen") == saf_opts["maxlen"]
            and bool(params.get("notrunc", False)) == bool(saf_opts["notrunc"])
            and bool(params.get("fast_intersection", True)) == bool(saf_opts["fast_intersection"])
            and bool(params.get("gwg_hard", False)) == bool(saf_opts["gwg_hard"])
            and bool(params.get("pialfilter", False)) == bool(saf_opts["pialfilter"])
            and params.get("random_seed", 12345) == saf_opts["random_seed"]
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _saf_complete(
    output_dir: Path,
    *,
    fod_path: Optional[Path] = None,
    fs_dir: Optional[Path] = None,
    config: Optional[ProductOrchestratorConfig] = None,
) -> bool:
    qc_path = output_dir / "saf_qc.json"
    manifest_path = output_dir / "saf_manifest.json"
    tck_path = output_dir / "SAF.tck"
    vtk_path = output_dir / "SAF.vtk"
    if not _qc_completed(qc_path) or not tractography_readable(tck_path, tck_path):
        return False
    try:
        qc = _read_json(qc_path)
        manifest = _read_json(manifest_path)
        from tractography.saf_backend.provenance import IMPLEMENTATION_REVISION

        for record in (qc, manifest):
            implementation = record.get("implementation")
            if not isinstance(implementation, dict) or implementation.get("revision") != IMPLEMENTATION_REVISION:
                return False
        if fod_path is not None and not _manifest_inputs_match(
            manifest_path,
            {"fod": fod_path},
            "inputs",
        ):
            return False
        if fs_dir is not None:
            if not Path(fs_dir).is_dir():
                return False
            recorded_inputs = manifest.get("inputs") or {}
            surface_records = recorded_inputs.get("fs_surface_inputs")
            if isinstance(surface_records, dict) and surface_records:
                for rel_path, rec in surface_records.items():
                    if not _file_record_matches(rec, Path(fs_dir) / rel_path):
                        return False
            else:
                # Legacy SAF manifests only recorded the directory stat (whose mtime_ns
                # changes on log writes or folder moves); validate required surface files instead.
                from tractography.saf import SAF_FS_CORE_RELATIVE_PATHS

                if not all(_nonempty_file(Path(fs_dir) / rel) for rel in SAF_FS_CORE_RELATIVE_PATHS):
                    return False
        if config is not None and not _saf_parameters_current(config, manifest_path):
            return False
        scientific_summary = qc.get("scientific_output_summary")
        if not isinstance(scientific_summary, dict):
            return False
        length_summary = scientific_summary.get("length_mm")
        if not isinstance(length_summary, dict):
            return False
        configured_max = (manifest.get("parameters") or {}).get("maxlen")
        return (
            int(qc.get("streamline_count", 0) or 0) > 0
            and int(scientific_summary.get("streamline_count", 0) or 0)
            == int(qc.get("streamline_count", 0) or 0)
            and bool(scientific_summary.get("all_points_finite"))
            and (
                configured_max is None
                or float(length_summary.get("max", float("inf")))
                <= float(configured_max) + 1e-3
            )
            and not qc.get("streamline_count_error")
            and not qc.get("vtk_export_error")
            and _nonempty_file(vtk_path)
        )
    except (OSError, TypeError, ValueError):
        return False


def _normalize_targets(config: ProductOrchestratorConfig) -> tuple[str, ...]:
    if not config.closure_applied:
        return _with_closure(config).targets
    # Tracking variants carry a deliberate subset of the closed targets: only validate and order it.
    requested = {target.strip().lower() for target in config.targets if target.strip()}
    unsupported = sorted(requested - set(TARGET_ORDER))
    if unsupported:
        raise ValueError(f"Unsupported orchestrator target(s): {', '.join(unsupported)}")
    return tuple(target for target in TARGET_ORDER if target in requested)


def _provided_tractography(config: ProductOrchestratorConfig) -> tuple[str, ...]:
    """Bundle targets whose tractogram the user supplied as a file (no tracking is needed for them)."""

    return tuple(name for name, value in (
        ("wma", config.wma_input_tractography), ("tractcloud", config.tractcloud_input_tractography),
        ("saf", config.saf_pregenerated_tractogram)) if value is not None)


def _with_closure(config: ProductOrchestratorConfig) -> ProductOrchestratorConfig:
    """Apply the prerequisite closure once: targets, tractography algorithms and provenance."""

    if config.closure_applied:
        return config
    closure = orchestrator_closure(
        config.targets,
        tractography_backend=config.tractography_backend,
        bundle_backend=config.bundle_backend,
        microstructure_run_free_water=config.microstructure_run_free_water,
        microstructure_run_noddi=config.microstructure_run_noddi,
        microstructure_run_dki=config.microstructure_run_dki,
        microstructure_run_ifw=config.microstructure_run_ifw,
        wma_source_explicit=bool(config.bundle_tractography_backend),
        provided_tractography=_provided_tractography(config),
        excluded=config.excluded_targets,  # K5: skipped targets are never added or expanded
        bundle_sources=config.bundle_sources,
    )
    from shared.target_closure import provenance_map
    required_by = {target: tuple(value) for target, value in
                   provenance_map(closure, config.target_required_by).items() if target in closure.targets}
    targets = closure.targets
    backend = config.tractography_backend
    if "tractography" in targets:
        backend = closure.algorithms_text
    return replace(config, targets=targets, tractography_backend=backend,
                   target_required_by=required_by, closure_applied=True,
                   closure_algorithm_requesters={**config.closure_algorithm_requesters,
                                                 **{key: tuple(value) for key, value in closure.added_algorithms.items()}})


def closure_notice_for(config: ProductOrchestratorConfig) -> str:
    """C4 one-line notice for a config whose closure was applied (empty when nothing was added)."""

    from shared.algorithm_selection import algorithms
    from shared.target_closure import Closure, closure_notice
    required_by = {target: tuple(value) for target, value in config.target_required_by.items()}
    ordered = {target: required_by[target] for target in config.targets if target in required_by}
    return closure_notice(Closure(
        targets=tuple(config.targets), tractography_algorithms=algorithms(config.tractography_backend),
        requested=tuple(t for t in config.targets if t not in ordered), required_by=ordered,
        added_algorithms={key: tuple(value) for key, value in config.closure_algorithm_requesters.items()}))


def _upstream_reason(selected, upstream: str, missing_text: str) -> str:
    """Q2: a stage that is already in this run must not be told to "select" it."""

    if upstream in selected:
        from shared.target_closure import DISPLAY_NAMES
        return f"{DISPLAY_NAMES.get(upstream, upstream)} is in this run but produced no output (see its task)"
    return missing_text


REGIONAL_STATISTICS_SKIPPED = "skipped_no_parcellation"


def regional_statistics_note(parcellation, log=None) -> Optional[str]:
    """C8: parcellation is not added for microstructure; say so when ROI statistics are skipped."""

    if parcellation is not None:
        return None
    _emit("[Microstructure] Regional statistics skipped: parcellation was not selected", log)
    return REGIONAL_STATISTICS_SKIPPED


def mask_failure_message(reason: str) -> str:
    """C7: one wording for the log line and the blocked reasons when the automatic mask fails."""

    return f"Automatic brain mask failed: {reason}. Provide a brain mask file (NIfTI) or run Prepare to install the mask runtime."


def _task_name_for_target(target: str, config: ProductOrchestratorConfig) -> str:
    if target == "preprocessing":
        return "preprocessing.dwi"
    if target == "segmentation":
        return "segmentation.ddseg"
    if target == "parcellation":
        return "parcellation.ddparcel"
    if target == "surface":
        return "surface.ddsurfer"
    if target == "surface_postprocess":
        return "surface.ddsurfer_postprocess"
    if target == "microstructure":
        return "microstructure.dti"
    if target == "microstructure_freewater":
        return "microstructure.freewater"
    if target == "microstructure_noddi":
        return "microstructure.noddi"
    if target == "microstructure_dki":
        return "microstructure.dki"
    if target == "microstructure_ifw":
        return "microstructure.ifw"
    if target == "tractography":
        return "tractography." + _primary_tractography_backend(config)
    if target == "bundles":
        return "bundles.wmql"
    if target == "connectome":
        _, run_sift2 = _resolved_connectome_flags(config, _primary_tractography_backend(config))
        run_fiber_count, _ = _resolved_connectome_flags(config, _primary_tractography_backend(config))
        if run_sift2 and not run_fiber_count:
            return "connectome.sift2_weighted"
        return "connectome.streamline_count"
    if target == "saf":
        return "tractography.saf"
    if target == "wma":
        return "bundles.wma"
    if target == "tractcloud":
        return "bundles.tractcloud"
    return target


def _resolve_raw_inputs(subject_root: Path, output_root: Optional[Path] = None) -> dict[str, Path]:
    from shared.pipeline import resolve_raw_brain_mask_path

    input_dir = subject_root / "input"
    return {
        "dwi": input_dir / "data.nii.gz",
        "bval": input_dir / "bvals",
        "bvec": input_dir / "bvecs",
        "mask": resolve_raw_brain_mask_path(subject_root, output_root=output_root),
    }


def _resolve_analysis_inputs(
    subject_root: Path,
    subject_id: str,
    output_root: Optional[Path] = None,
) -> dict[str, Path]:
    """Return the current preprocessing bundle, or canonical raw inputs (W2b: one predicate for every reuse point)."""

    if _preprocessing_complete(subject_root, subject_id, output_root):
        outputs = _preprocessing_outputs(subject_root, subject_id, output_root)
        return {key: outputs[key] for key in ("dwi", "bval", "bvec", "mask")}
    return _resolve_raw_inputs(subject_root, output_root)


def _file_record_matches(record: object, path: Path) -> bool:
    from shared.cache_reuse import file_record_matches

    return file_record_matches(record, path, allow_relocated=True, require_same_name=True)


def _manifest_inputs_match(manifest_path: Path, inputs: dict[str, Path], field: str) -> bool:
    try:
        manifest = _read_json(manifest_path)
    except Exception:
        return False
    records = manifest.get(field)
    if not isinstance(records, dict):
        return False
    return all(_file_record_matches(records.get(key), path) for key, path in inputs.items())


def _dti_tracking_frame_current(manifest_path, inputs):
    """Gradient frame (batch 2): a det > 0 DTI tracking result made before the fix is not reused."""
    from tractography.dti import tracking_gradient_frame_current

    dwi = inputs.get('dwi') if isinstance(inputs, dict) else None
    return dwi is not None and tracking_gradient_frame_current(manifest_path, Path(dwi))


_TENSOR_KEY_FIELDS = ('conversion_implementation', 'preparation_implementation', 'tensor_implementation')


def _gradient_frame_no_op(dwi) -> bool:
    """G3: True when the gradient-frame fix leaves this DWI unchanged (item 8 pin); unreadable or unknown: False."""
    try:
        from shared.cache_key_pins import gradient_frame_fix_is_no_op
        return dwi is not None and gradient_frame_fix_is_no_op(dwi)
    except Exception:
        return False


def _tensor_bundle_key_current(record_path: Path, nested: bool = False, dwi=None) -> bool:
    """Gradient frame (batch 2, G3): a product of a DTI bundle is reused when the fix leaves its DWI unchanged, else only
    when its recorded bundle key (``record_path``, or a ``nested`` ``native_bundle.manifest``) equals the current key."""
    from types import SimpleNamespace
    from shared.cache_reuse import resolve_relocated_file
    from shared.pipeline import _native_manifest

    if _gradient_frame_no_op(dwi):
        return True
    try:
        record = _read_json(record_path)
        native = record['native_bundle']['manifest'] if nested else record
        search_dirs = [Path(dwi).parent] if dwi is not None else []
        source_paths = {}
        for key in ('dwi', 'bval', 'bvec', 'mask'):
            if key == 'dwi' and dwi is not None and Path(dwi).is_file():
                source_paths[key + '_path'] = Path(dwi)
            else:
                recorded_src = native['source_files'][key]['path']
                resolved = resolve_relocated_file(recorded_src, search_dirs)
                source_paths[key + '_path'] = resolved if resolved is not None else Path(recorded_src)
        raw = SimpleNamespace(subject_id=native.get('subject_id'), **source_paths)
        expected = _native_manifest(raw, SimpleNamespace(fit_method=native.get('fit_method')))
        if record.get('kind') == 'registered_dti_bundle' and record.get('implementation') != expected['preparation_implementation']:
            return False
        return all(native.get(key) == expected[key] for key in _TENSOR_KEY_FIELDS)
    except Exception:
        return False


def _ddseg_tensor_source_current(subject_root: Path, output_root: Optional[Path], qc: dict, source: Path) -> bool:
    """G3b: ``ddseg_source.json`` records the native bundle key the DDSeg run read (orchestrator runs only). A record
    without it (base era, standalone DDSeg) stays reusable only for an input that the fix leaves unchanged."""
    try:
        recorded_dwi = qc.get('source_dwi')
        if recorded_dwi and Path(recorded_dwi).is_file():
            dwi = Path(recorded_dwi)
        else:
            dwi = _resolve_analysis_inputs(subject_root, subject_root.name, output_root).get('dwi')
            if dwi is None or not Path(dwi).is_file():
                dwi = _resolve_raw_inputs(subject_root, output_root)['dwi']
    except Exception:
        dwi = None
    return _tensor_bundle_key_current(source, dwi=dwi)


def _dti_bundle_source_current(config, manifest_path, inputs):
    if not _manifest_inputs_match(manifest_path, inputs, 'raw_inputs'):
        return False
    if not _dti_tracking_frame_current(manifest_path, inputs):
        return False
    try:
        manifest = _read_json(manifest_path)
        params = manifest['parameters']
        dti_opts = _effective_dti_tracking_options(config)
        base_ok = (manifest.get('status') == 'completed'
                   and params.get('fit_method', '').lower() == dti_opts['fit_method'].lower()
                   and params.get('tracking_method') == 'deterministic'
                   and params.get('output_format') == 'trk'
                   and params.get('max_seed_voxels') == config.select_streamlines
                   and params.get('min_length_mm') == dti_opts['min_length_mm']
                   and params.get('max_length_mm') == dti_opts['max_length_mm'])
        if not base_ok:
            return False
        if config.dti_parameters:
            return (params.get('step_size_mm') == dti_opts['step_size_mm']
                    and params.get('max_angle_deg') == dti_opts['max_angle_deg']
                    and params.get('seed_density') == dti_opts['seed_density']
                    and params.get('min_fa') == dti_opts['min_fa']
                    and params.get('random_seed') == dti_opts['random_seed'])
        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _dti_bundle_qc_acceptable(config, qc_path, tractogram):
    if not _qc_completed(qc_path) or not _nonempty_file(tractogram):
        return False
    try:
        qc = _read_json(qc_path)
        dti_opts = _effective_dti_tracking_options(config)
        return (int(qc.get('streamline_count') or 0) > 0
                and bool(qc.get('streamlines_exists'))
                and float(qc['length_min_mm']) + 1e-3 >= dti_opts['min_length_mm']
                and float(qc['length_max_mm']) - 1e-3 <= dti_opts['max_length_mm'])
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _csd_bundle_parameters_current(config, manifest_path):
    try:
        params = _read_json(manifest_path)['parameters']
        csd_opts = _effective_csd_act_options(config)
        base_ok = (params.get('select_streamlines') == csd_opts['select_streamlines']
                   and params.get('min_length_mm') == csd_opts['min_length_mm']
                   and params.get('max_length_mm') == csd_opts['max_length_mm']
                   and params.get('random_seed') == csd_opts['random_seed']
                   and params.get('seeding') == csd_opts['seeding'])
        if not base_ok:
            return False
        if config.csd_act_parameters:
            return (params.get('algorithm', 'iFOD2') == csd_opts['algorithm']
                    and params.get('step_size_mm') == csd_opts['step_size_mm']
                    and params.get('cutoff') == csd_opts['cutoff']
                    and bool(params.get('use_sift2', True)) == bool(csd_opts['use_sift2']))
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _preprocessing_outputs(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> dict[str, Path]:
    layout = subject_layout(subject_root, output_root=output_root)
    stage_dir = _preproc_stage_dir(layout, subject_id)
    files_dir = layout.preproc if (layout.preproc / f"{subject_id}_dwi_final.nii.gz").is_file() else stage_dir
    return {
        "dwi": files_dir / f"{subject_id}_dwi_final.nii.gz",
        "bval": files_dir / f"{subject_id}_dwi_final.bval",
        "bvec": files_dir / f"{subject_id}_dwi_final.bvec",
        "mask": files_dir / f"{subject_id}_brain_mask_final.nii.gz",
        "manifest": stage_dir / f"{subject_id}_preproc_manifest.json",
        "qc": stage_dir / "05_qc" / f"{subject_id}_preproc_qc.json",
    }


def _resolved_preprocessing_stages(config: ProductOrchestratorConfig) -> Optional[tuple[str, ...]]:
    if config.preprocessing_stages is None:
        return None
    text = str(config.preprocessing_stages).strip()
    if not text:
        return None
    from shared.algorithm_selection import PREPROCESSING, algorithms
    return algorithms(text, PREPROCESSING, "denoise,eddy,topup")


def _has_user_supplied_mask(subject_root: Path) -> bool:
    mask_path = subject_root / "input" / "nodif_brain_mask.nii.gz"
    return mask_path.is_file() and not mask_path.with_name("nodif_brain_mask.manifest.json").is_file()


def _effective_preprocessing_mask_backend(
    config: ProductOrchestratorConfig,
    subject_root: Path,
    *,
    mask_supplied: Optional[bool] = None,
) -> str:
    stages = _resolved_preprocessing_stages(config)
    if stages is None:
        return config.brain_mask_backend
    if "brain_mask" in stages:
        return "pnl_cnn"
    if mask_supplied is None:
        mask_supplied = _has_user_supplied_mask(subject_root)
    return "provided" if mask_supplied else "pnl_cnn"


def _resolved_connectome_flags(
    config: ProductOrchestratorConfig,
    primary_tractography_backend: str,
) -> tuple[bool, bool]:
    """Return ``(run_fiber_count, run_sift2)`` for the selected connectome mode."""
    if config.connectome_metrics is None or not str(config.connectome_metrics).strip():
        return True, primary_tractography_backend == "csd_act"
    from shared.algorithm_selection import CONNECTOME, algorithms
    metrics = algorithms(config.connectome_metrics, CONNECTOME, "sift2")
    if primary_tractography_backend == "csd_act":
        return ("fiber_count" in metrics), ("sift2" in metrics)
    return True, False


def _stage_compute_device(config: ProductOrchestratorConfig, *, primary: str = "ddseg_device") -> str:
    """Resolve user-selected compute device for stages lacking explicit per-stage device flags."""
    order = (
        (primary, "ddseg_device", "surface_device", "brain_mask_device")
        if primary != "ddseg_device"
        else ("ddseg_device", "surface_device", "brain_mask_device")
    )
    chosen = "auto"
    for attr in order:
        raw = str(getattr(config, attr, "auto") or "auto").strip().lower()
        if raw and raw != "auto":
            chosen = raw
            break
    if chosen.startswith("cuda:"):
        return chosen
    if chosen in {"mps:0", "mps"}:
        return "mps"
    return chosen


def _preprocessing_config(
    config: ProductOrchestratorConfig,
    subject_root: Path,
    output_dir: Path,
    *,
    mask_supplied: Optional[bool] = None,
):
    from preprocessing import DwiPreprocessingConfig
    from shared.preprocessing_route import resolve_preprocessing_execution_backend

    execution_backend = resolve_preprocessing_execution_backend(config.preprocessing_execution_backend)
    mrtrix_bin_dir = config.preprocessing_mrtrix_bin_dir
    if execution_backend == "native" and mrtrix_bin_dir is None:
        mrtrix_bin_dir = config.mrtrix_bin_dir
    stages = _resolved_preprocessing_stages(config)
    run_denoise = True if stages is None else ("denoise" in stages)
    run_eddy = True if stages is None else ("eddy" in stages)
    run_topup = True if stages is None else ("topup" in stages)
    mask_backend = _effective_preprocessing_mask_backend(config, subject_root, mask_supplied=mask_supplied)
    return DwiPreprocessingConfig(
        subject_id=config.subject_id, input_root=subject_root, output_dir=output_dir,
        execute=True, skip=False,
        brain_mask_backend=mask_backend,
        brain_mask_device=config.brain_mask_device,
        pnl_mask_python=config.pnl_mask_python,
        pnl_mask_script=config.pnl_mask_script,
        pnl_mask_model_dir=config.pnl_mask_model_dir,
        pnl_mask_ants_bin_dir=config.pnl_mask_ants_bin_dir,
        pnl_mask_route=config.pnl_mask_route,
        force=config.preprocessing_force or (not config.resume),
        dipy_run_gibbs=config.preprocessing_dipy_run_gibbs,
        dipy_device=_stage_compute_device(config, primary="brain_mask_device"),
        mrtrix_bin_dir=mrtrix_bin_dir,
        fsl_bin_dir=config.preprocessing_fsl_bin_dir,
        execution_backend=execution_backend,
        reverse_phase_b0=config.preprocessing_reverse_phase_b0,
        phase_encoding_direction=config.preprocessing_phase_encoding_direction,
        readout_time=config.preprocessing_readout_time,
        eddy_threads=config.preprocessing_eddy_threads,
        eddy_second_level_model=config.preprocessing_eddy_second_level_model,
        run_denoise=run_denoise,
        run_eddy=run_eddy,
        run_topup=run_topup,
        output_root=config.output_root,
    )


def _preprocessing_complete(
    subject_root: Path, subject_id: str, output_root: Optional[Path] = None,
    *, config: Optional[ProductOrchestratorConfig] = None,
) -> bool:
    """W2b (T1 D1): the shared predicate decides; with a config the full cache key must also match.

    Without a config this is exactly ``preprocessed_outputs_usable`` (the same decision as
    ``resolve_preprocessed_input_bundle``): a completed manifest with cache-key version 5 or 6, its files, and raw-input
    signatures that match. With a config (preprocessing is selected) the settings must match too:
    the stored cache key must equal the key of the run that this config would make, so a changed PE direction, route or
    sidecar reruns preprocessing. A config that cannot resolve a PE direction never matches.
    """
    from shared.pipeline import current_preprocessed_outputs

    current = current_preprocessed_outputs(subject_root, output_root, subject_id)
    if current is None:
        return False
    if config is None:
        return True
    try:
        from preprocessing.pipeline import (
            _preprocessing_cache_key,
            inspect_preprocessing_backend,
            preprocessing_cache_key_matches,
        )
        from shared.pipeline import RawInputBundle

        expected = _preprocessing_config(config, subject_root, current.preproc_dir)
        if expected.force:
            return False
        raw = _resolve_raw_inputs(subject_root, output_root)
        bundle = RawInputBundle(
            subject_root=subject_root, subject_id=subject_id, input_dir=subject_root / "input",
            dwi_path=raw["dwi"], bval_path=raw["bval"], bvec_path=raw["bvec"], mask_path=raw["mask"],
            cache_root=subject_layout(subject_root, output_root=output_root).cache,
        )
        return preprocessing_cache_key_matches(
            current.cache_key,
            _preprocessing_cache_key(bundle, expected, inspect_preprocessing_backend(expected)),
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _preprocessing_pe_block(config: ProductOrchestratorConfig, subject_root: Path) -> Optional[str]:
    """Rule 4 (T1 D1): the message when preprocessing of this subject would run with no PE direction; else None."""
    from shared.pe_resolution import phase_encoding_block_reason

    stages = _resolved_preprocessing_stages(config)
    if stages is not None and "topup" in stages and "eddy" not in stages and config.preprocessing_reverse_phase_b0 is None:
        return (
            "Topup requires a reverse phase-encoding b=0 image (--preprocessing-reverse-phase-b0). "
            "Provide a reverse-PE b=0 image or uncheck Topup."
        )
    has_reverse_b0 = config.preprocessing_reverse_phase_b0 is not None and (stages is None or "topup" in stages)
    if stages is not None and "eddy" not in stages and not has_reverse_b0:
        return None
    return phase_encoding_block_reason(
        subject_root,
        user_phase_encoding=config.preprocessing_phase_encoding_direction,
        user_readout_time=config.preprocessing_readout_time,
        has_reverse_b0=has_reverse_b0,
    )


def _dwi_targets(config: ProductOrchestratorConfig) -> set[str]:
    """The targets that read the DWI (rule 4 blocks all of them when preprocessing is blocked)."""

    targets = {'preprocessing', 'segmentation', 'parcellation', 'surface', 'microstructure',
               'microstructure_freewater', 'microstructure_noddi', 'microstructure_dki', 'microstructure_ifw',
               'tractography'}
    if 'saf' in config.targets and config.saf_pregenerated_tractogram is None:
        targets.add('saf')
    return targets


def _with_preprocessing_pe_decision(config: ProductOrchestratorConfig) -> ProductOrchestratorConfig:
    """F3: decide rule 4 once, before the tracking variants are dispatched; every variant carries the decision.

    Preprocessing that is selected and would run with no PE direction blocks every DWI target of every variant: a
    later variant has no preprocessing target of its own and must not run on the raw DWI instead. Preprocessing that
    resume reuses is not blocked.
    """

    if config.preprocessing_pe_block is not None:
        return config
    block = ""
    if "preprocessing" in config.targets:
        subject_root = config.subject_root.expanduser().resolve()
        output_root = config.output_root.expanduser().resolve() if config.output_root is not None else None
        if not (config.resume and _preprocessing_complete(subject_root, config.subject_id, output_root, config=config)):
            block = _preprocessing_pe_block(config, subject_root) or ""
    return replace(config, preprocessing_pe_block=block)


def _resolve_segmentation(subject_root: Path, output_root: Optional[Path] = None) -> Optional[Path]:
    layout = subject_layout(subject_root, output_root=output_root)
    directory = _ddseg_stage_dir(layout)
    legacy_dir = layout.anatomy_input_dir("ddseg")
    candidates = [
        layout.tissue_segmentation / "SegmentationMap_GMWMCSF.nii.gz",
        directory / "SegmentationMap_GMWMCSF.nii.gz",
        legacy_dir / "SegmentationMap_GMWMCSF.nii.gz",
    ]
    if not legacy_dir.exists() and not legacy_dir.is_symlink():
        candidates.extend([
            subject_root / ".legacy_flat_outputs" / "ddseg" / "SegmentationMap_GMWMCSF.nii.gz",
            subject_root / "segmentation" / "SegmentationMap_GMWMCSF.nii.gz",
        ])
    return next((path for path in candidates if path.is_file()), None)


def _anatomy_input_bundle(
    subject_root: Path,
    subject_id: str,
    output_root: Optional[Path],
    brain_mask_config=None,
):
    """DWI bundle for DDSeg/DDParcel/DDSurfer: the preprocessed DWI when preprocessing completed.

    Tractography (CSD/ACT) consumes the preprocessed DWI, so the anatomy used
    for ACT must be derived from the same image; otherwise distortion/motion
    correction displaces the 5TT against the FODs.
    """

    from shared.pipeline import find_subject_root, resolve_preprocessed_input_bundle

    raw_bundle = find_subject_root(
        subject_root,
        subject_id,
        brain_mask_config=brain_mask_config,
        output_root=output_root,
    )
    return resolve_preprocessed_input_bundle(raw_bundle, output_root=output_root)


def _write_anatomy_source(path: Path, bundle, prepared_source=None, tensor_key=None) -> None:
    from shared.cache_reuse import file_records_equivalent, sha256_file
    from shared.pipeline import _cache_file_signature, _write_manifest

    base_sources = {key: _cache_file_signature(getattr(bundle, key + '_path'))
                    for key in ('dwi', 'bval', 'bvec', 'mask')}
    if prepared_source is not None:
        if (not isinstance(prepared_source, dict)
                or set(prepared_source.keys()) != set(base_sources.keys())
                or any(not file_records_equivalent(prepared_source.get(key), base_sources[key], allow_relocated=False)
                       for key in base_sources)):
            raise RuntimeError('Anatomical inputs changed after shared preparation; outputs are not reusable')
    sources = {
        key: {**sig, "sha256": sha256_file(getattr(bundle, key + '_path'))}
        for key, sig in base_sources.items()
    }
    record = {
        "kind": "anatomy_source",
        "version": 2,
        "subject_id": bundle.subject_id,
        "dwi": Path(bundle.dwi_path).resolve().as_posix(),
        "mask": Path(bundle.mask_path).resolve().as_posix(),
        "preprocessed": Path(bundle.input_dir).resolve() != (Path(bundle.subject_root) / "input").resolve(),
        "source_files": sources,
    }
    # G3b: the native bundle key the product read (DDSeg); the source paths above give the expected key.
    record.update({key: tensor_key.get(key) for key in _TENSOR_KEY_FIELDS} if tensor_key else {})
    _write_manifest(path, record)


def _anatomy_source_current(path, subject_root, output_root):
    from shared.cache_reuse import file_record_matches
    try:
        record = _read_json(path)
        if record.get('version') != 2 or not record.get('subject_id'):
            return False
        source_files = record.get('source_files')
        if not isinstance(source_files, dict):
            return False
        inputs = _resolve_analysis_inputs(subject_root, record['subject_id'], output_root)
        if set(source_files.keys()) != set(inputs.keys()):
            return False
        return all(
            file_record_matches(source_files.get(key), value, allow_relocated=True, require_same_name=True)
            for key, value in inputs.items()
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _anatomy_dwi_for_check(sources: dict[str, Optional[str]]) -> Optional[Path]:
    """Recorded anatomy DWI to compare against the CSD DWI (a mismatching one first)."""

    csd_dwi = sources.get("csd_dwi")
    recorded = [value for key, value in sources.items() if key != "csd_dwi" and value]
    for value in recorded:
        if csd_dwi and Path(value).resolve() != Path(csd_dwi).resolve():
            return Path(value)
    return Path(recorded[0]) if recorded else None


def _run_ddseg_world_qc_gate(
    config: "ProductOrchestratorConfig",
    segmentation: Optional[Path],
    parcellation: Optional[Path],
    qc_path: Path,
    tasks: list,
    log: Optional[Callable[[str], None]],
) -> Optional[str]:
    """World-space DDSeg-vs-DDParcel WM overlap gate; returns a failure reason or None."""

    if not config.execute:
        return None
    if segmentation is None or parcellation is None:
        _emit("[Orchestrator] WARNING: DDSeg world-space QC gate skipped (DDSeg or DDParcel output missing).", log)
        return None
    from anatomy.segmentation.world_qc import write_ddseg_world_qc

    try:
        record = write_ddseg_world_qc(segmentation, parcellation, qc_path, min_wm_dice=config.ddseg_min_wm_dice)
        wm_dice = float(record["metrics"]["wm_dice"])
        passed = record["status"] == "passed"
        reason = f"DDSeg WM vs DDParcel WM world-space Dice {wm_dice:.3f} (gate >= {config.ddseg_min_wm_dice:.2f})"
    except Exception as exc:
        passed = False
        reason = f"world-space QC could not be computed: {type(exc).__name__}: {exc}"
    if not passed:
        _emit(f"[Orchestrator] ERROR: DDSeg world-space QC gate FAILED: {reason}", log)
    else:
        _emit(f"[Orchestrator] {reason}", log)
    tasks.append(
        ProductTaskRecord(
            name="segmentation.ddseg_world_qc",
            status="completed" if passed else "failed",
            reason=reason,
            qc_path=qc_path,
            outputs={"qc": qc_path.as_posix()},
        )
    )
    return None if passed else reason


def _recorded_source_dwi(path: Path, key: str) -> Optional[str]:
    try:
        value = _read_json(path).get(key)
    except Exception:
        return None
    return str(value) if value else None


def _resolve_parcellation(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> Optional[Path]:
    layout = subject_layout(subject_root, output_root=output_root)
    stage_dir = _ddparcel_stage_dir(layout)
    directory = layout.anatomy_input_dir("ddparcel")
    candidates = [
        stage_dir / f"{subject_id}-DDSurfer-wmparc.nii.gz",
        stage_dir / f"{subject_id}_ddparcel_wmparc_labels.nii.gz",
        layout.brain_parcellation / f"{subject_id}_parcellation.nii.gz",
        directory / f"{subject_id}_parcellation.nii.gz",
        directory / f"{subject_id}_ddparcel_wmparc_labels.nii.gz",
        directory / f"{subject_id}-DDSurfer-wmparc.nii.gz",
    ]
    if not directory.exists() and not directory.is_symlink():
        candidates.extend([
            subject_root / ".legacy_flat_outputs" / "ddparcel" / f"{subject_id}-DDSurfer-wmparc.nii.gz",
            subject_root / "parcellation" / "wmparc.nii.gz",
        ])
    return next((path for path in candidates if path.is_file()), None)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_atlas_t2(model_assets_dir: Optional[Path] = None) -> Path:
    return model_asset_path(
        "Resources/Data/100HCP-population-mean-T2.nii.gz",
        repo_root=_repo_root(),
        explicit_root=model_assets_dir,
    )


def _default_ddseg_weights(model_assets_dir: Optional[Path] = None) -> Path:
    return model_asset_path("segmentation/weights", repo_root=_repo_root(), explicit_root=model_assets_dir)


def _segmentation_outputs(subject_root: Path, output_root: Optional[Path] = None) -> dict[str, Path]:
    layout = subject_layout(subject_root, output_root=output_root)
    directory = _ddseg_stage_dir(layout)
    return {
        "segmentation": directory / "SegmentationMap_GMWMCSF.nii.gz",
        "gm_probability": directory / "ProbabilisticMap_GM.nii.gz",
        "wm_probability": directory / "ProbabilisticMap_WM.nii.gz",
        "csf_probability": directory / "ProbabilisticMap_CSF.nii.gz",
        "qc": directory / "ddseg_qc.json",
    }


def _segmentation_complete(subject_root: Path, output_root: Optional[Path] = None) -> bool:
    outputs = _segmentation_outputs(subject_root, output_root)
    if not all(_nonempty_file(path) for path in outputs.values()):
        return False
    try:
        qc = _read_json(outputs["qc"])
        probability_qc = qc.get("probability_qc")
        if not isinstance(probability_qc, dict):
            return False
        mass_fraction = float(probability_qc.get("tissue_mass_valid_fraction", 0.0))
        label_agreement = float(probability_qc.get("label_agreement", 0.0))
        schema_version = int(qc.get('schema_version') or 0)
        from shared.pipeline import _artifact_record
        artifacts = {key: _artifact_record(path, verify_content=True) for key, path in outputs.items() if key != 'qc'}
        recorded_artifacts = qc.get('output_artifacts')
        if (not isinstance(recorded_artifacts, dict)
                or set(recorded_artifacts.keys()) != set(artifacts.keys())
                or any(
                    not isinstance(recorded_artifacts.get(key), dict)
                    or recorded_artifacts[key].get('sha256') != artifacts[key]['sha256']
                    for key in artifacts
                )):
            return False
        if not _ddseg_tensor_source_current(subject_root, output_root, qc, outputs['qc'].parent / 'ddseg_source.json'):
            return False
    except Exception:
        return False
    from anatomy.segmentation.orientation import ORIENTATION_CONVENTION
    from anatomy.segmentation.qc import DDSEG_QC_SCHEMA_VERSION
    source = outputs['qc'].parent / 'ddseg_source.json'
    if source.exists():
        if not _anatomy_source_current(source, subject_root, output_root):
            return False
    elif qc.get('source_dwi'):
        # Upgrade old executed-run records rather than blessing their path alone.
        return False

    return (
        qc.get("status") == "completed"
        and schema_version >= DDSEG_QC_SCHEMA_VERSION
        and qc.get("orientation_convention") == ORIENTATION_CONVENTION
        and qc.get("probability_semantics") == "four_class_softmax_tissue_channels_v1"
        and bool(probability_qc.get("finite_and_bounded"))
        and mass_fraction >= 0.999
        and label_agreement >= 0.999
    )


def _parcellation_outputs(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> dict[str, Path]:
    layout = subject_layout(subject_root, output_root=output_root)
    directory = _ddparcel_stage_dir(layout)
    return {
        "wmparc": directory / f"{subject_id}-DDSurfer-wmparc.nii.gz",
        "wmparc_reg": directory / f"{subject_id}-DDSurfer-wmparc-Reg.mgz",
        "fa_reg_norm": directory / f"{subject_id}-dti-FractionalAnisotropy-Reg-NormMasked.nii.gz",
        "trace_reg_norm": directory / f"{subject_id}-dti-Trace-Reg-NormMasked.nii.gz",
        "min_eig_reg_norm": directory / f"{subject_id}-dti-MinEigenvalue-Reg-NormMasked.nii.gz",
        "mid_eig_reg_norm": directory / f"{subject_id}-dti-MidEigenvalue-Reg-NormMasked.nii.gz",
    }


def _parcellation_complete(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> bool:
    from shared.cache_reuse import file_record_matches, resolve_relocated_file
    from shared.scalar_qc import scalar_qc_current

    outputs = _parcellation_outputs(subject_root, subject_id, output_root)
    source = outputs['wmparc'].parent / 'ddparcel_source.json'
    if source.exists() and not _anatomy_source_current(source, subject_root, output_root):
        return False
    inputs = _resolve_analysis_inputs(subject_root, subject_id, output_root)
    receipt = outputs['wmparc'].parent / 'ddparcel_preparation.json'
    if receipt.exists():
        from anatomy.parcellation.pipeline import DDPARCEL_CONTRACT_VERSION
        from shared.pipeline import _artifact_record
        try:
            record = _read_json(receipt)
            if record.get('contract_version') != DDPARCEL_CONTRACT_VERSION:
                return False
            rec_sources = record.get('source_inputs')
            if (not isinstance(rec_sources, dict)
                    or set(rec_sources.keys()) != set(inputs.keys())
                    or any(not file_record_matches(rec_sources.get(key), path, allow_relocated=True, require_same_name=True)
                           for key, path in inputs.items())):
                return False
            recorded_inputs = record.get('inputs')
            if not isinstance(recorded_inputs, dict) or not recorded_inputs:
                return False
            # Filter out `.py` source files from legacy v1 receipts so CodeOverlay edits
            # never invalidate verified DDParcel outputs.
            non_py_inputs = {
                path: digest for path, digest in recorded_inputs.items()
                if Path(str(path)).suffix.lower() != '.py'
            }
            if not non_py_inputs:
                return False
            layout = subject_layout(subject_root, output_root=output_root)
            from anatomy.parcellation.pipeline import _default_weights_dir
            default_weights = _default_weights_dir()
            search_dirs = [
                subject_root / "input",
                layout.preproc,
                layout.cache,
                default_weights,
                *(p for p in (default_weights.glob("*") if default_weights.is_dir() else ()) if p.is_dir()),
            ]
            resolved_manifests: list[Path] = []
            for recorded_path, digest in non_py_inputs.items():
                target = resolve_relocated_file(recorded_path, search_dirs, subject_root=subject_root)
                if target is None or _artifact_record(target)['sha256'] != digest:
                    return False
                if target.name == 'manifest.json':
                    resolved_manifests.append(target)
            # G3: the receipt holds the sha256 of the registered bundle manifest the product was made from.
            if len(resolved_manifests) != 1 or not _tensor_bundle_key_current(
                resolved_manifests[0], nested=True, dwi=inputs.get('dwi')
            ):
                return False
        except (OSError, ValueError, TypeError, AttributeError):
            return False
    elif not _gradient_frame_no_op(inputs.get('dwi')):
        return False  # G3: no receipt, so the bundle it was made from is unknown
    return scalar_qc_current(
        outputs["wmparc"].parent / "ddparcel_qc.json",
        list(outputs.values()),
        source_paths={"native_mask": inputs["mask"]} if inputs.get("mask") is not None else None,
    )


def _surface_outputs(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> dict[str, Path]:
    layout = subject_layout(subject_root, output_root=output_root)
    native_dir = _ddsurfer_stage_dir(layout) / "pred_results_SlicerDSpace" / "native" / subject_id
    return {
        "white_lh": native_dir / f"{subject_id}_predicted_wm_lh.stl",
        "white_rh": native_dir / f"{subject_id}_predicted_wm_rh.stl",
        "pial_lh": native_dir / f"{subject_id}_predicted_pial_lh.stl",
        "pial_rh": native_dir / f"{subject_id}_predicted_pial_rh.stl",
    }


def _surface_complete(subject_root: Path, subject_id: str, output_root: Optional[Path] = None,
                      *, config: Optional[ProductOrchestratorConfig] = None) -> bool:
    from anatomy.surface.backend_bridge import sha256, upstream_record
    from anatomy.surface.pipeline import (
        SURFACE_PIPELINE_CONTRACT_VERSION,
        SurfaceConfig,
        _surface_outputs_match,
        inspect_surface_resources,
    )
    from shared.cache_reuse import names_equal, resolve_relocated_file

    layout = subject_layout(subject_root, output_root=output_root)
    surface_root = _ddsurfer_stage_dir(layout)
    try:
        manifest = json.loads((surface_root / 'surface_manifest.json').read_text(encoding='utf-8'))
        qc = json.loads((surface_root / 'surface_qc.json').read_text(encoding='utf-8'))
        if (manifest.get('upstream_commit') != upstream_record()['commit']
                or manifest.get('status') != 'completed' or not qc.get('automatic_qc_passed')):
            return False
        # Raw resume must reach upstream preflight, which verifies the complete
        # input/runtime signature and final-result receipt before skipping work.
        # Both 'registered' and 'shared_raw' record complete input/output SHA-256 receipts.
        input_mode = manifest.get('input_mode')
        if input_mode not in ('registered', 'shared_raw') or manifest.get('version', 0) < 3:
            return False
        if manifest.get('pipeline_contract_version', SURFACE_PIPELINE_CONTRACT_VERSION) != SURFACE_PIPELINE_CONTRACT_VERSION:
            return False
        if manifest.get('subject_id') != subject_id:
            return False
        if manifest.get('predict_mode', 'all') != 'all':
            return False
        expected = config or ProductOrchestratorConfig(subject_id=subject_id, subject_root=subject_root, targets=('surface',))
        # Execution/runtime knobs (cpu_threads, max_gpu_gib, device, runtime path, subject_root path)
        # do not alter scientific validity; precision and explicit atlas content remain strict.
        if manifest.get('precision') != expected.surface_precision:
            return False
        inputs, outputs = manifest.get('input_sha256', {}), manifest.get('output_sha256', {})
        if not isinstance(inputs, dict) or not isinstance(outputs, dict):
            return False
        # Ignore `.py` entries from legacy v3 manifests so CodeOverlay edits never trigger reruns.
        non_py_inputs = {
            path: digest for path, digest in inputs.items()
            if Path(str(path)).suffix.lower() != '.py'
        }
        if len(non_py_inputs) < 15 or len(outputs) != 8:
            return False

        search_dirs: list[Path] = [subject_root / 'input', layout.preproc, layout.cache]
        try:
            res = inspect_surface_resources(SurfaceConfig(
                subject_id=subject_id,
                subject_root=subject_root,
                output_dir=surface_root,
                template_dir=expected.surface_template_dir,
                checkpoint_root=expected.surface_checkpoint_root,
                registration_atlas=expected.surface_atlas_t2,
                model_assets_dir=expected.model_assets_dir,
            ))
            for key in ('template_dir', 'checkpoint_root'):
                if res.get(key):
                    search_dirs.append(Path(res[key]))
            if res.get('registration_atlas'):
                search_dirs.append(Path(res['registration_atlas']).parent)
        except Exception:
            pass

        if expected.surface_atlas_t2 is not None:
            atlas_path = expected.surface_atlas_t2.expanduser().resolve()
            if not atlas_path.is_file():
                return False
            expected_atlas_sha = sha256(atlas_path)
            recorded_atlas_path = (manifest.get('resources') or {}).get('registration_atlas')
            matched_atlas_sha = None
            if recorded_atlas_path and recorded_atlas_path in non_py_inputs:
                matched_atlas_sha = non_py_inputs[recorded_atlas_path]
            else:
                for p, d in non_py_inputs.items():
                    if names_equal(p, atlas_path):
                        matched_atlas_sha = d
                        break
            if matched_atlas_sha is not None:
                if matched_atlas_sha != expected_atlas_sha:
                    return False
            elif recorded_atlas_path and Path(recorded_atlas_path).is_file():
                if sha256(recorded_atlas_path) != expected_atlas_sha:
                    return False
            elif recorded_atlas_path and str(Path(recorded_atlas_path).resolve()) != str(atlas_path):
                return False

        verified_entries: list[tuple[Path, str]] = []
        for recorded_path, digest in non_py_inputs.items():
            raw_p = Path(str(recorded_path))
            if raw_p.exists() or raw_p.is_symlink():
                if raw_p.is_symlink() or sha256(raw_p) != digest:
                    return False
                verified_entries.append((raw_p, digest))
            else:
                relocated = resolve_relocated_file(recorded_path, search_dirs, subject_root=subject_root)
                if relocated is None or relocated.is_symlink() or sha256(relocated) != digest:
                    return False
                verified_entries.append((relocated, digest))

        if input_mode == 'shared_raw':
            # Ensure the current analysis bundle (raw vs preprocessed, or modified DWI/bval/bvec/mask)
            # matches the verified inputs recorded in this shared_raw manifest.
            analysis_inputs = _resolve_analysis_inputs(subject_root, subject_id, output_root)
            for analysis_path in analysis_inputs.values():
                if not analysis_path.is_file():
                    return False
                current_sha = sha256(analysis_path)
                if not any(
                    names_equal(rec_path, analysis_path) and rec_sha == current_sha
                    for rec_path, rec_sha in verified_entries
                ):
                    return False

        native = surface_root / 'pred_results_SlicerDSpace/native' / subject_id
        required_paths = [
            *_surface_outputs(subject_root, subject_id, output_root).values(),
            *(native / f'{hemi}.{kind}.obj' for hemi in ('lh', 'rh') for kind in ('white', 'pial')),
        ]
        if not _surface_outputs_match(outputs, required_paths):
            return False
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    return outputs_readable(_surface_outputs(subject_root, subject_id, output_root).values())


def _surface_postprocess_native_dir(
    subject_root: Path,
    subject_id: str,
    output_root: Optional[Path] = None,
) -> Path:
    layout = subject_layout(subject_root, output_root=output_root)
    stage_native = _ddsurfer_stage_dir(layout) / "pred_results_SlicerDSpace" / "native" / subject_id
    if stage_native.is_dir():
        return stage_native
    if any((layout.cortical_surface / f"{hemi}.{kind}.obj").is_file() for hemi in ("lh", "rh") for kind in ("white", "pial")):
        return layout.cortical_surface
    return (
        layout.anatomy_input_dir("ddsurfer")
        / "pred_results_SlicerDSpace"
        / "native"
        / subject_id
    )


def _surface_postprocess_native_ready(native_dir: Path, subject_id: str, mode: str) -> bool:
    hemispheres = ("lh",) if mode == "left" else ("rh",) if mode == "right" else ("lh", "rh")
    if all((native_dir / f'{hemisphere}.{surface}.obj').is_file()
           for hemisphere in hemispheres for surface in ('white', 'pial')):
        return True
    return all(
        (native_dir / f"{subject_id}_predicted_{surface}_{hemisphere}_orig.stl").is_file()
        for hemisphere in hemispheres
        for surface in ("wm", "pial")
    )


def _surface_postprocess_wmparc_path(subject_id: str, mri_dir: Path) -> Optional[Path]:
    for candidate in (
        mri_dir / "DDSurfer-wmparc.nii.gz",
        mri_dir / f"{subject_id}-DDSurfer-wmparc.nii.gz",
    ):
        if candidate.is_file():
            return candidate
    return None


def _surface_postprocess_outputs(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> dict[str, Path]:
    layout = subject_layout(subject_root, output_root=output_root)
    stage_structural = _ddsurfer_postprocess_stage_dir(layout)
    if stage_structural == layout.stage_cache("01_anatomical_priors/surface_morphometry/structural"):
        stats_root = layout.stage_cache("01_anatomical_priors/surface_morphometry/stats")
    else:
        stats_root = layout.outputs / "05_statistics" / "ddsurfer" / "postprocess"
    return {
        "manifest": stage_structural / "manifest.json",
        "qc": stage_structural / "qc.json",
        "surf": stage_structural / "surf",
        "label": stage_structural / "label",
        "stats": stats_root / "stats",
    }


def _surface_postprocess_required_files(structural_root: Path, mode: str = "whole") -> tuple[Path, ...]:
    hemispheres = ("lh",) if mode == "left" else ("rh",) if mode == "right" else ("lh", "rh")
    return (
        structural_root / "mri" / "brain.mgz",
        *(structural_root / "surf" / f"{hemisphere}.{surface}" for hemisphere in hemispheres for surface in ("white", "pial", "inflated", "sphere", "curv")),
    )


def _legacy_postprocess_sizes_match(artifacts: dict, required: list[Path], structural_root: Path) -> bool:
    """Check 1-to-1 byte-size match for legacy pre-sha256 postprocess artifact records."""
    from shared.cache_reuse import names_equal, paths_equal

    unused = dict(artifacts)
    resolved_root = structural_root.resolve()
    for path in required:
        if not path.is_file():
            return False
        exact = str(path.resolve())
        key = exact if exact in unused else next((k for k in unused if paths_equal(k, path)), None)
        if key is None:
            try:
                rel = tuple(os.path.normcase(p) for p in path.resolve().relative_to(resolved_root).parts)
            except ValueError:
                rel = ()
            matches = [
                k for k in unused
                if rel and tuple(os.path.normcase(p) for p in Path(str(k)).parts[-len(rel):]) == rel
            ]
            if len(matches) != 1:
                matches = [k for k in unused if names_equal(k, path)]
            if len(matches) == 1:
                key = matches[0]
        if key is None:
            return False
        entry = unused.pop(key)
        if not isinstance(entry, dict) or int(entry.get("size", -1)) != path.stat().st_size:
            return False
    return not unused


def _surface_postprocess_complete(
    subject_root: Path,
    subject_id: str,
    output_root: Optional[Path] = None,
    *,
    mode: str = "whole",
    native_dir: Optional[Path] = None,
    atlases: Optional[tuple[str, ...]] = None,
    runtime: Optional[Path] = None,
    freesurfer_home: Optional[Path] = None,
) -> bool:
    outputs = _surface_postprocess_outputs(subject_root, subject_id, output_root)
    structural_root = outputs["manifest"].parent
    try:
        manifest = json.loads(outputs['manifest'].read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    if native_dir is None:
        canonical_native = _surface_postprocess_native_dir(subject_root, subject_id, output_root)
        recorded_native = Path(manifest['native_dir']) if manifest.get('native_dir') else None
        native_dir = canonical_native if canonical_native.is_dir() else (recorded_native or canonical_native)
    hemis = ('lh',) if mode == 'left' else ('rh',) if mode == 'right' else ('lh', 'rh')
    if (manifest.get('kind') == 'ddsurfer_surface_only_postprocess' or
            any((native_dir / f'{hemi}.{kind}.obj').is_file() for hemi in hemis for kind in ('white', 'pial'))):
        from anatomy.surface.backend_bridge import native_surface_hashes, sha256, upstream_record
        from shared.cache_reuse import artifact_map_matches, resolve_relocated_file
        from shared.surface_runtime import surface_runtime_identity, surface_runtime_matches
        try:
            current = native_surface_hashes(native_dir, mode)
            if (manifest.get('status') != 'completed'
                    or manifest.get('upstream_commit') != upstream_record()['commit']
                    or any(manifest.get('native_sha256', {}).get(k) != v for k, v in current.items())):
                return False
            expected_atlases = list(atlases or ('aparc', 'aparc.a2009s'))
            signature = manifest.get('cache_signature') or {}
            if signature.get('atlases') != expected_atlases:
                return False
            if signature.get('mode') != mode:
                return False
            recorded_rt = signature.get('surface_runtime')
            if runtime is not None or freesurfer_home is not None:
                if not surface_runtime_matches(recorded_rt, surface_runtime_identity(runtime, freesurfer_home)):
                    return False
            elif recorded_rt is not None:
                try:
                    current_rt = surface_runtime_identity(None, None)
                except Exception:
                    current_rt = None
                if current_rt is not None:
                    if not surface_runtime_matches(recorded_rt, current_rt):
                        return False
                else:
                    record = Path(recorded_rt['home']) / ('runtime.json' if recorded_rt['backend'] == 'native' else 'build-stamp.txt')
                    if (sha256(record) if record.is_file() else None) != recorded_rt.get('record_sha256'):
                        return False
            if signature.get('brain_source'):
                brain_target = resolve_relocated_file(
                    signature['brain_source'],
                    (subject_root / 'mri', subject_root / 'reference', subject_root),
                    subject_root=subject_root,
                )
                if brain_target is None or sha256(brain_target) != signature.get('brain_sha256'):
                    return False
            qc = _read_json(outputs['qc'])
            integrity = qc.get('integrity') or {}
            checks = integrity.get('checks')
            if (integrity.get('version') != 1 or integrity.get('automatic_qc_passed') is not True
                    or not isinstance(checks, dict) or not checks or not all(value is True for value in checks.values())):
                return False
            from anatomy.surface.postprocess_qc import postprocess_output_paths, validate_postprocess_outputs
            artifacts = integrity.get('output_artifacts')
            required = postprocess_output_paths(structural_root, hemis, expected_atlases, stats_dir=outputs['stats'])
            if not artifact_map_matches(artifacts, required, root=structural_root, allow_relocated=True):
                legacy_no_sha = (
                    isinstance(artifacts, dict)
                    and len(artifacts) == len(required)
                    and all(not (isinstance(entry, dict) and entry.get('sha256')) for entry in artifacts.values())
                    and _legacy_postprocess_sizes_match(artifacts, required, structural_root)
                )
                if not (legacy_no_sha and validate_postprocess_outputs(
                    structural_root, hemis, expected_atlases, stats_dir=outputs['stats']
                ).get('automatic_qc_passed') is True):
                    return False
            if not all(_nonempty_file(structural_root / 'label' / f'{hemi}.{atlas}.annot')
                       and _nonempty_file(outputs['stats'] / f'{hemi}.{atlas}.stats')
                       for hemi in hemis for atlas in expected_atlases):
                return False
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
    return (
        _nonempty_file(outputs["manifest"])
        and _qc_completed(outputs["qc"])
        and all(_nonempty_file(path) for path in _surface_postprocess_required_files(structural_root, mode))
    )


def _surface_postprocess_saf_fs_dir(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> Optional[Path]:
    """Return a SAF-compatible postprocess root when whole-surface outputs are complete."""

    outputs = _surface_postprocess_outputs(subject_root, subject_id, output_root)
    structural_root = outputs["manifest"].parent
    if not _surface_postprocess_complete(subject_root, subject_id, output_root):
        return None
    return structural_root


def _act_prep_outputs(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> dict[str, Path]:
    layout = subject_layout(subject_root, output_root=output_root)
    act_dir = _try_dir_with_marker(
        layout.act_prep,
        layout.outputs / "04_tractography" / "act_prep",
        ("act_prep_qc.json", "act_prep_manifest.json"),
    )
    return {
        "five_tt": act_dir / f"{subject_id}_5tt_from_labels.nii.gz",
        "gmwmi": act_dir / f"{subject_id}_gmwmi_from_labels.nii.gz",
        "manifest": act_dir / "act_prep_manifest.json",
        "qc": act_dir / "act_prep_qc.json",
    }


def _act_anatomy_current(
    qc: dict,
    manifest: dict,
    *,
    allow_ddseg_only: bool = False,
    subject_root: Optional[Path] = None,
    search_dirs: tuple[Path, ...] = (),
) -> bool:
    """Require anatomical evidence separately from the MRtrix format check."""
    from shared.cache_reuse import resolve_relocated_file

    parcellation = (manifest.get("inputs") or {}).get("parcellation")
    if not isinstance(parcellation, dict) or not parcellation.get("exists"):
        return bool(allow_ddseg_only and manifest.get("allow_ddseg_only") is True
                    and qc.get("anatomical_prior_status") == "ddseg_only"
                    and qc.get("sgm_from_ddparcel") is False)
    try:
        volume = float(qc["five_tt_stats"]["channel_volume_voxel_units"]["sgm"])
        target = resolve_relocated_file(
            parcellation.get("path") or "",
            search_dirs,
            subject_root=subject_root,
        )
        return (qc.get("sgm_from_ddparcel") is True and math.isfinite(volume) and volume > 0
                and target is not None
                and _file_record_matches(parcellation, target))
    except (KeyError, TypeError, ValueError):
        return False


def _act_prep_complete(subject_root: Path, subject_id: str, output_root: Optional[Path] = None, *, allow_ddseg_only: bool = False) -> bool:
    from tractography.act_prep import ACT_PREP_VERSION

    outputs = _act_prep_outputs(subject_root, subject_id, output_root)
    if not (outputs["five_tt"].is_file() and outputs["gmwmi"].is_file() and _qc_completed(outputs["qc"])):
        return False
    try:
        qc = _read_json(outputs["qc"])
        layout = subject_layout(subject_root, output_root=output_root)
        search_dirs = (
            _ddparcel_stage_dir(layout),
            layout.brain_parcellation,
            _ddseg_stage_dir(layout),
            layout.tissue_segmentation,
        )
        return (int(qc.get("version") or 0) >= ACT_PREP_VERSION
                and _act_anatomy_current(
                    qc,
                    _read_json(outputs["manifest"]),
                    allow_ddseg_only=allow_ddseg_only,
                    subject_root=subject_root,
                    search_dirs=search_dirs,
                ))
    except Exception:
        return False


def _microstructure_dti_outputs(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> dict[str, Path]:
    layout = subject_layout(subject_root, output_root=output_root)
    micro_stage = _microstructure_stage_dir(layout)
    dti_dir = micro_stage / "dti"
    regional_dir = micro_stage / "regional_microstructure"
    outputs = {
        "fa": dti_dir / f"{subject_id}_dti_FA.nii.gz",
        "md": dti_dir / f"{subject_id}_dti_MD.nii.gz",
        "ad": dti_dir / f"{subject_id}_dti_AD.nii.gz",
        "rd": dti_dir / f"{subject_id}_dti_RD.nii.gz",
        "l1": dti_dir / f"{subject_id}_dti_L1.nii.gz",
        "l2": dti_dir / f"{subject_id}_dti_L2.nii.gz",
        "l3": dti_dir / f"{subject_id}_dti_L3.nii.gz",
        "trace": dti_dir / f"{subject_id}_dti_Trace.nii.gz",
        "dec": dti_dir / f"{subject_id}-dti-DEC.nrrd",
        "qc": dti_dir / "dti_qc.json",
        "manifest": micro_stage / "manifest.json",
    }
    if _resolve_parcellation(subject_root, subject_id, output_root) is not None:
        outputs.update({
            "roi_stats_csv": regional_dir / f"{subject_id}_ROIWise-Microstructure.csv",
            "roi_stats_json": regional_dir / f"{subject_id}_ROIWise-Microstructure.json",
        })
    return outputs


def _microstructure_dti_complete(subject_root: Path, subject_id: str, output_root: Optional[Path] = None, *, fit_method=None) -> bool:
    from microstructure.pipeline import DTI_KEYS, roi_statistics_current
    from shared.scalar_qc import scalar_qc_current

    outputs = _microstructure_dti_outputs(subject_root, subject_id, output_root)
    if fit_method is not None:
        try:
            recorded_method = str(_read_json(outputs["manifest"]).get("fit_method") or "").lower()
        except (OSError, ValueError, AttributeError):
            return False
        if recorded_method != str(fit_method).lower():
            return False
    atlas = _resolve_parcellation(subject_root, subject_id, output_root)
    if atlas is not None:
        regional = _microstructure_stage_dir(subject_layout(subject_root, output_root=output_root)) / "regional_microstructure"
        if not roi_statistics_current(
            regional / f"{subject_id}_ROIWise-Microstructure.json",
            regional / f"{subject_id}_ROIWise-Microstructure.csv",
            roi_label_map=atlas,
            required_metrics=DTI_KEYS,
            brain_mask_path=_resolve_analysis_inputs(subject_root, subject_id, output_root)["mask"],
        ):
            return False
    return outputs["dec"].is_file() and scalar_qc_current(outputs["qc"], [outputs[key] for key in ("fa", "md", "ad", "rd", "l1", "l2", "l3", "trace")]) and _manifest_inputs_match(
        outputs["manifest"],
        _resolve_analysis_inputs(subject_root, subject_id, output_root),
        "raw_input_bundle",
    ) and _tensor_bundle_key_current(  # G3: the native bundle key it was made from
        outputs["manifest"], nested=True, dwi=_resolve_analysis_inputs(subject_root, subject_id, output_root).get("dwi"))


def _microstructure_freewater_outputs(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> dict[str, Path]:
    layout = subject_layout(subject_root, output_root=output_root)
    freewater_dir = _microstructure_stage_dir(layout) / "freewater"
    return {
        "fwf": freewater_dir / f"{subject_id}_fw_fraction.nii.gz",
        "fw_fa": freewater_dir / f"{subject_id}_fw_FA.nii.gz",
        "fw_md": freewater_dir / f"{subject_id}_fw_MD.nii.gz",
        "valid_mask": freewater_dir / f"{subject_id}_fw_tissue_valid_mask.nii.gz",
        "qc": freewater_dir / "freewater_qc.json",
        "manifest": freewater_dir / "freewater_manifest.json",
        "progress": freewater_dir / "freewater_progress.json",
    }


def _microstructure_freewater_complete(subject_root: Path, subject_id: str, output_root: Optional[Path] = None, *, config=None) -> bool:
    from shared.scalar_qc import scalar_qc_current

    outputs = _microstructure_freewater_outputs(subject_root, subject_id, output_root)
    return _optional_microstructure_options_match(config, outputs["manifest"], "freewater") and scalar_qc_current(outputs["qc"], [outputs[key] for key in ("fwf", "fw_fa", "fw_md", "valid_mask")]) and _manifest_inputs_match(
        outputs["manifest"],
        _resolve_analysis_inputs(subject_root, subject_id, output_root),
        "raw_input_bundle",
    )


def _microstructure_ifw_outputs(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> dict[str, Path]:
    from microstructure.ifw import ifw_output_paths

    directory = _microstructure_stage_dir(subject_layout(subject_root, output_root=output_root)) / "ifw"
    paths = ifw_output_paths(subject_id, directory)
    return {"ifw": paths["ifw"], "fw_volume_fraction": paths["fw_volume_fraction"], "manifest": paths["record"]}


def _ifw_sidecar(config: "ProductOrchestratorConfig", inputs: dict[str, Path]) -> Optional[Path]:
    """The DWI JSON sidecar next to the analysis DWI, else next to the raw DWI (SPEC-GAP: design names input/dwi.json)."""
    candidates = [inputs["dwi"]]
    try:
        candidates.append(_resolve_raw_inputs(config.subject_root.expanduser().resolve())["dwi"])
    except Exception:
        pass
    for dwi in candidates:
        name = dwi.name
        for suffix in (".nii.gz", ".nii"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        for stem in (name, "dwi"):
            sidecar = dwi.with_name(stem + ".json")
            if sidecar.is_file():
                return sidecar
    return None


def _ifw_config(config: "ProductOrchestratorConfig", inputs: dict[str, Path], roi_label_map: Optional[Path] = None):
    from microstructure.ifw import IfwConfig

    root = config.subject_root.expanduser().resolve()
    output_root = config.output_root
    freewater = _microstructure_freewater_outputs(root, config.subject_id, output_root)
    segmentation = _segmentation_outputs(root, output_root)
    return IfwConfig(
        subject_id=config.subject_id,
        fw_fraction_path=freewater["fwf"],
        csf_probability_path=segmentation["csf_probability"],
        mask_path=inputs["mask"],
        bval_path=inputs["bval"],
        bvec_path=inputs["bvec"],
        output_dir=_microstructure_stage_dir(subject_layout(root, output_root=output_root)) / "ifw",
        echo_time_ms=config.microstructure_ifw_echo_time_ms,
        dwi_sidecar_path=_ifw_sidecar(config, inputs),
        tissue_t2_ms=config.microstructure_ifw_t2_gm_ms,
        csf_t2_ms=config.microstructure_ifw_t2_csf_ms,
        roi_label_map=roi_label_map,
    )


def _microstructure_ifw_complete(config: "ProductOrchestratorConfig", inputs: dict[str, Path]) -> bool:
    from microstructure.ifw import IfwBlocked, ifw_outputs_current, resolve_echo_time

    try:
        ifw_config = _ifw_config(config, inputs)
        echo_time, source = resolve_echo_time(ifw_config.echo_time_ms, ifw_config.dwi_sidecar_path)
        return ifw_outputs_current(ifw_config, echo_time, source)
    except (IfwBlocked, OSError, ValueError, KeyError):
        return False


def _free_water_ineligible(inputs: dict[str, Path]) -> str:
    """Empty when the gradient table has three b-value groups (DIPY ``check_multi_b``), else the user message."""
    from microstructure.ifw import free_water_eligibility
    import numpy as np

    if not Path(inputs["bval"]).is_file():
        return ""  # a missing input is reported by the raw-input check
    try:
        bvals = np.loadtxt(inputs["bval"], dtype=float).ravel()
    except ValueError:
        return ""  # an unreadable b-value file is reported by input validation
    return free_water_eligibility(bvals)[1]


# LE-4: rough disk need of each product as a multiple of the DWI file size (an estimate: it only warns, never blocks).
_DISK_FACTOR_BY_TARGET = {
    "preprocessing": 3.0, "segmentation": 1.0, "parcellation": 1.0, "surface": 3.0, "surface_postprocess": 1.0,
    "microstructure": 1.0, "microstructure_freewater": 1.0, "microstructure_noddi": 2.0, "microstructure_dki": 1.0,
    "microstructure_ifw": 0.2, "tractography": 6.0, "bundles": 1.0, "connectome": 0.5,
}
_STREAMLINE_EXPORT_BYTES = 2048  # one streamline of about 150 points in one export format
_STREAMLINE_EXPORTS = 3  # tck, trk and vtk
_DDPARCEL_RECOMMENDED_RAM_GIB = 5.5
_DDPARCEL_CRITICAL_RAM_GIB = 2.5


def _probe_dwi_uncompressed_bytes_and_odd_axes(dwi: Path) -> tuple[Optional[int], int]:
    """Header-only probe of uncompressed 4D float32 DWI byte footprint and odd spatial axes."""
    path = Path(dwi)
    if not path.is_file():
        return None, 0
    name = path.name.lower()
    try:
        if name.endswith((".nhdr", ".nrrd")):
            import nrrd

            header = nrrd.read_header(str(path))
            sizes = [int(v) for v in header.get("sizes", ())]
            if len(sizes) == 4 and all(s > 0 for s in sizes):
                list_axis = next(
                    (i for i, kind in enumerate(header.get("kinds", ())) if kind in ("list", "vector")),
                    3,
                )
                spatial = [s for i, s in enumerate(sizes) if i != list_axis]
                odd_axes = sum(1 for s in spatial[:3] if s % 2 == 1)
                return int(math.prod(sizes) * 4), odd_axes
        elif name.endswith((".nii.gz", ".nii")):
            import nibabel as nib

            img = nib.load(str(path))
            shape = tuple(int(v) for v in img.shape)
            if len(shape) == 4 and all(s > 0 for s in shape):
                itemsize = max(4, int(img.get_data_dtype().itemsize))
                odd_axes = sum(1 for s in shape[:3] if s % 2 == 1)
                return int(math.prod(shape) * itemsize), odd_axes
    except Exception:
        pass
    return None, 0


def estimate_run_disk_bytes(
    dwi_bytes: int,
    targets: Iterable[str],
    select_streamlines: int,
    *,
    uncompressed_dwi_bytes: Optional[int] = None,
    preprocessing_eddy: bool = True,
    preprocessing_topup: bool = False,
    preprocessing_odd_axes: int = 0,
) -> int:
    """LE-4: DWI file size times a per-product factor, plus streamlines x bytes x exports for tractography.

    When ``preprocessing`` runs Eddy/Topup (MRtrix ``dwifslpreproc`` or ``preprocessing/fsl_native.py``),
    several uncompressed 4D NIfTI/MIF scratch volumes coexist on disk (``dwi.mif``, ``eddy_in.nii``,
    ``dwi_post_eddy``, ``result.mif``, plus ``applytopup_in.nii`` / ``applytopup_corrected.mif`` and
    odd-axis padded ``.mif`` intermediates when Topup runs), totaling ~5x-9x the uncompressed 4D DWI size.
    """
    chosen = set(targets)
    dwi_sz = max(int(dwi_bytes), 0)
    total = sum(_DISK_FACTOR_BY_TARGET.get(target, 0.0) for target in chosen if target != "preprocessing") * dwi_sz
    if "preprocessing" in chosen:
        if uncompressed_dwi_bytes is not None and int(uncompressed_dwi_bytes) > 0:
            uncomp = int(uncompressed_dwi_bytes)
        else:
            # Compressed .nii.gz DWI is typically ~3x smaller than uncompressed float32 4D scratch.
            uncomp = dwi_sz * 3
        if preprocessing_eddy or preprocessing_topup:
            copies = 5.0
            if preprocessing_topup:
                copies += 2.0 + float(max(0, min(3, int(preprocessing_odd_axes))))
            total += max(3.0 * dwi_sz, copies * uncomp)
        else:
            total += max(3.0 * dwi_sz, 2.0 * uncomp)
    if "tractography" in chosen:
        total += max(int(select_streamlines), 0) * _STREAMLINE_EXPORT_BYTES * _STREAMLINE_EXPORTS
    return int(total)


def _disk_space_warning(
    dwi: Path,
    targets: Iterable[str],
    select_streamlines: int,
    output_root: Path,
    *,
    config: Optional["ProductOrchestratorConfig"] = None,
) -> str:
    """LE-4: a warning when the free space on ``output_root`` is below the estimate, else an empty string."""
    try:
        dwi_path = Path(dwi)
        dwi_bytes = dwi_path.stat().st_size
        probe = Path(output_root)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free = shutil.disk_usage(probe).free
    except OSError:
        return ""
    chosen = set(targets)
    preproc_eddy = True
    preproc_topup = False
    uncomp_bytes: Optional[int] = None
    odd_axes = 0
    if "preprocessing" in chosen:
        if config is not None:
            stages = _resolved_preprocessing_stages(config)
            preproc_eddy = True if stages is None else ("eddy" in stages)
            run_topup = True if stages is None else ("topup" in stages)
            preproc_topup = bool(run_topup and config.preprocessing_reverse_phase_b0 is not None)
        uncomp_bytes, odd_axes = _probe_dwi_uncompressed_bytes_and_odd_axes(dwi_path)
        if uncomp_bytes is None and dwi_path.name.lower().endswith(".nii"):
            uncomp_bytes = dwi_bytes
    needed = estimate_run_disk_bytes(
        dwi_bytes,
        chosen,
        select_streamlines,
        uncompressed_dwi_bytes=uncomp_bytes,
        preprocessing_eddy=preproc_eddy,
        preprocessing_topup=preproc_topup,
        preprocessing_odd_axes=odd_axes,
    )
    if needed <= 0 or free >= needed:
        return ""
    gib = 1024 ** 3
    scratch_note = (
        " (includes uncompressed 4D Eddy/Topup scratch files)"
        if "preprocessing" in chosen and (preproc_eddy or preproc_topup)
        else ""
    )
    return (
        f"Disk space: the selected products need about {needed / gib:.1f} GB (estimate){scratch_note} but {probe.as_posix()} has "
        f"{free / gib:.1f} GB free. Free space or choose another output folder; the run is not blocked."
    )


def _ddparcel_host_memory_preflight(
    memory_snapshot: Optional[dict[str, Optional[float]]] = None,
    *,
    strict: bool = False,
) -> tuple[str, str]:
    """Check available host RAM and Windows commit headroom before DDParcel parcellation.

    Coordinates with DDParcel's reduced/streamed host probability-tensor working set while catching
    both physical RAM exhaustion and Windows commit-limit exhaustion. Returns ``(level, message)``
    where ``level`` is one of ``'ok'``, ``'warn'``, ``'critical'``, or ``'block'``.
    """
    snap = memory_snapshot
    if snap is None:
        snap = {}
        try:
            from shared.hardware_adapt import query_host_memory_snapshot

            snap = dict(query_host_memory_snapshot() or {})
        except Exception:
            snap = {}
        try:
            from shared.platform_info import available_host_ram_bytes

            platform_avail = available_host_ram_bytes()
            if platform_avail is None:
                snap["available_ram_gib"] = None
            else:
                snap["available_ram_gib"] = float(platform_avail) / float(1024 ** 3)
            snap["effective_available_ram_gib"] = None
        except Exception:
            pass
    avail = snap.get("available_ram_gib")
    commit_avail = snap.get("commit_available_gib")
    effective = snap.get("effective_available_ram_gib")
    if effective is None:
        parts = [v for v in (avail, commit_avail) if v is not None]
        effective = min(parts) if parts else None
    if effective is None:
        return "ok", ""

    details: list[str] = []
    if avail is not None:
        details.append(f"{avail:.1f} GiB available RAM")
    if commit_avail is not None:
        details.append(f"{commit_avail:.1f} GiB Windows commit headroom")
    summary = ", ".join(details) if details else f"{effective:.1f} GiB effective headroom"

    if effective < _DDPARCEL_CRITICAL_RAM_GIB:
        commit_note = (
            " Windows commit headroom is critically tight and host allocation may fail with MemoryError/bad_alloc."
            if commit_avail is not None and commit_avail < _DDPARCEL_CRITICAL_RAM_GIB
            else " Running DDParcel under this memory deficit risks OOM crash or severe swap thrashing."
        )
        msg = (
            f"DDParcel host memory critically low ({summary}; minimum working set "
            f"~{_DDPARCEL_CRITICAL_RAM_GIB:.1f} GiB, recommended {_DDPARCEL_RECOMMENDED_RAM_GIB:.1f} GiB)."
            f"{commit_note} Close memory-heavy applications or increase the Windows paging file before running DDParcel."
        )
        return ("block" if strict else "critical"), msg

    if effective < _DDPARCEL_RECOMMENDED_RAM_GIB:
        msg = (
            f"Available host memory for DDParcel is {summary} "
            f"(below the recommended {_DDPARCEL_RECOMMENDED_RAM_GIB:.1f} GiB); "
            "close other memory-heavy applications if inference slows down or runs out of memory."
        )
        return "warn", msg
    return "ok", ""


def _incomplete_weights_reason(relative: str, model_assets_dir: Optional[Path]) -> str:
    """LE-2: a block reason when the weights folder exists but lacks manifest-recorded files (interrupted download).

    A folder that is not there at all is left to the run (it fails with the install hint); only a partial one is
    caught here, with a stat-only check. An explicit asset root skips the resolver's check, so it is made here too.
    """
    from shared.model_assets import (
        ModelAssetIntegrityError, _load_asset_manifest_records, incomplete_asset_message, incomplete_manifest_files)

    try:
        folder = model_asset_path(relative, repo_root=_repo_root(), explicit_root=model_assets_dir)
    except ModelAssetIntegrityError as exc:
        return str(exc)
    if not folder.is_dir():
        return ""
    depth = len(Path(relative).parts)
    problems = incomplete_manifest_files(folder.parents[depth - 1], relative, _load_asset_manifest_records(_repo_root()))
    return incomplete_asset_message(folder, problems) if problems else ""


def _surface_gpu_decision(config: ProductOrchestratorConfig, *, planning: bool = False) -> tuple[str, str]:
    """LE-3: ("ok"|"cpu"|"block", message) for the DDSurfer GPU memory need; unknown means ok.

    U5: under a cohort schedule another subject may hold the GPU, and the surface stage's own GPU admission waits for
    it, so the check is skipped. R3-N3: the same holds when the batch runner starts several subjects at once without a
    schedule (SLICERDSPACE_PARALLEL_SUBJECTS > 1): the free memory it would see includes another subject's use. A plan
    (``planning=True``, GUI thread) never starts the torch probe; it uses only a result that an earlier probe cached.
    """
    try:
        parallel_subjects = int(os.environ.get("SLICERDSPACE_PARALLEL_SUBJECTS", "") or 1)
    except ValueError:
        parallel_subjects = 1
    try:
        from shared.cohort_schedule import cohort_active

        if cohort_active() or parallel_subjects > 1:
            return "ok", ""
        from anatomy.surface.backend_bridge import python_executable
        from shared.environment import surface_gpu_memory_decision

        return surface_gpu_memory_decision(
            config.surface_device,
            Path(python_executable(_optional_interpreter(config.surface_python_bin))),
            cached_only=planning,
        )
    except Exception:
        return "ok", ""


def _noddi_ineligible(inputs: dict[str, Path]) -> str:
    """LE-1: empty when the DWI has at least two non-zero b-shells, else the user message (same rounding as the NODDI stage)."""
    from microstructure.pipeline import MicrostructureConfig, noddi_nonzero_shells
    import numpy as np

    if not Path(inputs["bval"]).is_file():
        return ""  # a missing input is reported by the raw-input check
    try:
        bvals = np.loadtxt(inputs["bval"], dtype=float).ravel()
    except ValueError:
        return ""  # an unreadable b-value file is reported by input validation
    shells = noddi_nonzero_shells(bvals, MicrostructureConfig.noddi_b0_threshold)
    if len(shells) >= 2:
        return ""
    found = ", ".join(f"{shell:g}" for shell in shells) or "none"
    return (
        f"NODDI needs at least 2 non-zero b-shells; this DWI has {len(shells)} (b={found}). "
        "Deselect NODDI or use multi-shell data."
    )


def _microstructure_noddi_outputs(subject_root: Path, subject_id: str, output_root: Optional[Path] = None) -> dict[str, Path]:
    layout = subject_layout(subject_root, output_root=output_root)
    noddi_dir = _microstructure_stage_dir(layout) / "noddi"
    return {
        "ndi": noddi_dir / f"{subject_id}_noddi_NDI.nii.gz",
        "odi": noddi_dir / f"{subject_id}_noddi_ODI.nii.gz",
        "isovf": noddi_dir / f"{subject_id}_noddi_IsoVF.nii.gz",
        "valid_mask": noddi_dir / f"{subject_id}_noddi_tissue_valid_mask.nii.gz",
        "rmse": noddi_dir / f"{subject_id}_noddi_RMSE.nii.gz",
        "nrmse": noddi_dir / f"{subject_id}_noddi_NRMSE.nii.gz",
        "qc": noddi_dir / "noddi_qc.json",
        "manifest": noddi_dir / "noddi_manifest.json",
        "progress": noddi_dir / "noddi_progress.json",
    }


def _microstructure_noddi_complete(subject_root: Path, subject_id: str, output_root: Optional[Path] = None, *, config=None) -> bool:
    from shared.scalar_qc import scalar_qc_current

    outputs = _microstructure_noddi_outputs(subject_root, subject_id, output_root)
    return _optional_microstructure_options_match(config, outputs["manifest"], "noddi") and scalar_qc_current(outputs["qc"], [outputs[key] for key in ("ndi", "odi", "isovf", "valid_mask", "rmse", "nrmse")]) and _manifest_inputs_match(
        outputs["manifest"],
        _resolve_analysis_inputs(subject_root, subject_id, output_root),
        "raw_input_bundle",
    )


def _optional_microstructure_options_match(config, manifest_path, stage):
    if config is None:
        return True
    from microstructure.pipeline import (
        MicrostructureConfig,
        _expected_free_water_manifest,
        _expected_noddi_manifest,
        _free_water_manifest_matches,
        _noddi_manifest_matches,
    )
    from shared.pipeline import RawInputBundle

    try:
        inputs = _resolve_analysis_inputs(config.subject_root, config.subject_id, config.output_root)
        raw = RawInputBundle(config.subject_root, config.subject_id, inputs["dwi"].parent,
                             inputs["dwi"], inputs["bval"], inputs["bvec"], inputs["mask"])
        options = MicrostructureConfig(config.subject_id, raw, None, manifest_path.parent,
            free_water_chunk_size=config.microstructure_free_water_chunk_size,
            free_water_engine=config.microstructure_free_water_engine,
            free_water_n_jobs=config.microstructure_free_water_n_jobs,
            free_water_vox_per_chunk=config.microstructure_free_water_vox_per_chunk,
            free_water_max_fraction_for_tissue=config.microstructure_free_water_max_fraction_for_tissue)
        actual = _read_json(manifest_path)
        if stage == "freewater":
            return _free_water_manifest_matches(actual, _expected_free_water_manifest(options))
        return _noddi_manifest_matches(actual, _expected_noddi_manifest(options))
    except (OSError, KeyError, ValueError):
        return False


def _act_inputs_current(csd_manifest_path: Path, *, allow_ddseg_only: bool = False) -> bool:
    """True when the CSD manifest's 5TT/GMWMI are unchanged, current-version ACT prep outputs."""

    from shared.cache_reuse import resolve_relocated_file
    from tractography.act_prep import ACT_PREP_VERSION

    try:
        csd_resolved = Path(csd_manifest_path).resolve()
        inferred_root = next(
            (ancestor for ancestor in csd_resolved.parents[:7]
             if (ancestor / "input").is_dir() or (ancestor / "cache").is_dir()),
            None,
        )
        act_search_dirs: list[Path] = []
        anatomy_search_dirs: list[Path] = []
        if inferred_root is not None:
            layout = subject_layout(inferred_root)
            act_search_dirs.extend([layout.act_prep, layout.outputs / "04_tractography" / "act_prep"])
            anatomy_search_dirs.extend([
                _ddseg_stage_dir(layout),
                layout.tissue_segmentation,
                _ddparcel_stage_dir(layout),
                layout.brain_parcellation,
            ])

        dependencies = _read_json(csd_manifest_path).get("dependencies") or {}
        act_paths: dict[str, Path] = {}
        for key in ("five_tt", "gmwmi"):
            rec = dependencies.get(key) or {}
            resolved = resolve_relocated_file(rec.get("path") or "", act_search_dirs, subject_root=inferred_root)
            if resolved is None or not _file_record_matches(rec, resolved):
                return False
            act_paths[key] = resolved
        act_dir = act_paths["five_tt"].parent
        act_qc = _read_json(act_dir / "act_prep_qc.json")
        act_manifest = _read_json(act_dir / "act_prep_manifest.json")
        if act_qc.get("status") != "completed" or int(act_qc.get("version") or 0) < ACT_PREP_VERSION:
            return False
        if not _act_anatomy_current(
            act_qc,
            act_manifest,
            allow_ddseg_only=allow_ddseg_only,
            subject_root=inferred_root,
            search_dirs=tuple(anatomy_search_dirs),
        ):
            return False
        inputs = act_manifest.get("inputs") or {}
        for key in ("segmentation", "parcellation"):
            record = inputs.get(key)
            if isinstance(record, dict) and record.get("exists"):
                target = resolve_relocated_file(record.get("path") or "", anatomy_search_dirs, subject_root=inferred_root)
                if target is None or not _file_record_matches(record, target):
                    return False
        for record in (inputs.get("probabilities") or {}).values():
            if isinstance(record, dict) and record.get("exists"):
                target = resolve_relocated_file(record.get("path") or "", anatomy_search_dirs, subject_root=inferred_root)
                if target is None or not _file_record_matches(record, target):
                    return False
        return True
    except Exception:
        return False


def _csd_act_complete(
    qc_path: Path,
    manifest_path: Path,
    tractogram: Path,
    tractogram_trk: Path,
    tractogram_vtk: Path,
    weights: Path,
    analysis_inputs: dict[str, Path],
    *,
    allow_ddseg_only: bool = False,
    use_sift2: bool = True,
) -> bool:
    """Require current inputs and decoded output evidence before CSD/ACT reuse.

    The recorded 5TT/GMWMI must still be the current-version ACT prep
    outputs built from the current DDSeg/DDParcel files, so a tractogram built
    from an outdated 5TT (e.g. mirrored DDSeg or pre-v3 ventral-DC sGM) is never reused.
    """

    from tractography.csd import CSD_ACT_MANIFEST_VERSION

    if not _qc_completed(qc_path) or not _manifest_inputs_match(
        manifest_path,
        analysis_inputs,
        "dependencies",
    ):
        return False
    if not _act_inputs_current(manifest_path, allow_ddseg_only=allow_ddseg_only):
        return False
    try:
        qc = _read_json(qc_path)
        manifest = _read_json(manifest_path)
        summary = qc.get("scientific_output_summary")
        parameters = manifest.get("parameters")
        if not isinstance(summary, dict) or not isinstance(parameters, dict):
            return False
        tck = summary.get("tck")
        trk = summary.get("trk")
        vtk = summary.get("vtk")
        sift2 = summary.get("sift2")
        required_items = (tck, trk, vtk, sift2) if use_sift2 else (tck, trk, vtk)
        if not all(isinstance(item, dict) for item in required_items):
            return False
        if int(manifest.get("version") or 0) < CSD_ACT_MANIFEST_VERSION:
            return False
        expected_count = int(parameters.get("select_streamlines", 0) or 0)
        length_summary = tck.get("length_mm")
        if not isinstance(length_summary, dict):
            return False
        sift2_ok = (
            (
                int(sift2.get("weight_count", 0) or 0) == expected_count
                and bool(sift2.get("all_finite"))
                and bool(sift2.get("all_nonnegative"))
                and _file_record_matches(sift2.get("file"), weights)
            )
            if use_sift2
            else (bool(parameters.get("use_sift2", True)) is False)
        )
        return (
            expected_count > 0
            and int(tck.get("streamline_count", 0) or 0) == expected_count
            and int(trk.get("streamline_count", 0) or 0) == expected_count
            and int(vtk.get("streamline_count", 0) or 0) == expected_count
            and sift2_ok
            and bool(tck.get("all_points_finite"))
            and bool(trk.get("all_points_finite"))
            and float(length_summary.get("min", -1.0)) + 1e-3
            >= float(parameters.get("min_length_mm", 0.0))
            and float(length_summary.get("max", float("inf"))) - 1e-3
            <= float(parameters.get("max_length_mm", 0.0))
            and _file_record_matches(tck.get("file"), tractogram)
            and _file_record_matches(trk.get("file"), tractogram_trk)
            and _file_record_matches(vtk.get("file"), tractogram_vtk)
        )
    except (OSError, TypeError, ValueError):
        return False


def _sift2_weights_invalid_reason(
    sift2_weights: Path,
    tractogram: Path,
    csd_manifest_path: Path,
    csd_qc_path: Path,
    *,
    use_sift2: bool,
) -> Optional[str]:
    """Return ``None`` only when SIFT2 is enabled and ``sift2_weights`` is provenance-verified against ``tractogram``."""
    if not use_sift2:
        return "SIFT2 disabled for CSD/ACT"
    if not tractogram.is_file():
        return "missing TCK tractogram"
    if not sift2_weights.is_file():
        return "missing SIFT2 weights"
    try:
        if sift2_weights.stat().st_size <= 0 or tractogram.stat().st_size <= 0:
            return "empty SIFT2 weights or tractogram file"
    except OSError:
        return "unreadable SIFT2 weights or tractogram file"
    if not csd_manifest_path.is_file() or not csd_qc_path.is_file():
        return "missing CSD/ACT manifest or QC provenance to verify SIFT2 weights"
    try:
        manifest = _read_json(csd_manifest_path)
        qc = _read_json(csd_qc_path)
    except (OSError, TypeError, ValueError):
        return "unreadable CSD/ACT manifest or QC provenance for SIFT2 weights"
    if not isinstance(manifest, dict) or not isinstance(qc, dict):
        return "invalid CSD/ACT manifest or QC provenance for SIFT2 weights"
    if manifest.get("status") != "completed" or qc.get("status") != "completed":
        return "CSD/ACT manifest or QC is not completed"
    params = manifest.get("parameters")
    if isinstance(params, dict) and params.get("use_sift2", True) is False:
        return "CSD/ACT manifest recorded use_sift2=False"
    outputs = manifest.get("outputs")
    if isinstance(outputs, dict) and "sift2_weights" in outputs and not outputs.get("sift2_weights"):
        return "CSD/ACT manifest recorded no SIFT2 weights output"
    summary = qc.get("scientific_output_summary")
    if not isinstance(summary, dict):
        return "CSD/ACT QC is missing scientific_output_summary"
    tck = summary.get("tck")
    sift2 = summary.get("sift2")
    if not isinstance(tck, dict) or not isinstance(sift2, dict):
        return "CSD/ACT QC is missing TCK or SIFT2 summary records"
    try:
        tck_count = int(tck.get("streamline_count", 0) or 0)
        weight_count = int(sift2.get("weight_count", 0) or 0)
    except (TypeError, ValueError):
        return "CSD/ACT QC has invalid streamline or SIFT2 weight counts"
    if tck_count <= 0 or weight_count != tck_count:
        return "SIFT2 weight count does not match CSD/ACT streamline count"
    if not bool(sift2.get("all_finite")) or not bool(sift2.get("all_nonnegative")):
        return "CSD/ACT QC recorded invalid SIFT2 weights"
    if not _file_record_matches(tck.get("file"), tractogram):
        return "SIFT2 weights do not match current tractogram"
    if not _file_record_matches(sift2.get("file"), sift2_weights):
        return "SIFT2 weights file does not match CSD/ACT QC provenance"
    return None


def _sift2_weights_current(
    sift2_weights: Path,
    tractogram: Path,
    csd_manifest_path: Path,
    csd_qc_path: Path,
    *,
    use_sift2: bool,
) -> bool:
    """Return True only when SIFT2 is enabled and ``sift2_weights`` matches the active tractogram."""
    return (
        _sift2_weights_invalid_reason(
            sift2_weights,
            tractogram,
            csd_manifest_path,
            csd_qc_path,
            use_sift2=use_sift2,
        )
        is None
    )


def _dki_config(config: ProductOrchestratorConfig, inputs: dict[str, Path]):
    from microstructure.dki import DkiConfig
    from shared.pipeline import RawInputBundle

    root = config.subject_root.expanduser().resolve()
    dki_exec = {"device": _stage_compute_device(config), **dict(config.microstructure_dki_execution or {})}
    return DkiConfig(
        subject_id=config.subject_id,
        raw_input_bundle=RawInputBundle(
            subject_root=root, subject_id=config.subject_id, input_dir=inputs["dwi"].parent,
            **{f"{key}_path": inputs[key] for key in ("dwi", "bval", "bvec", "mask")},
        ),
        output_dir=_microstructure_stage_dir(subject_layout(root, output_root=config.output_root)) / "dki",
        fit_method=config.microstructure_dki_fit_method,
        matlab_executable=config.microstructure_dki_matlab_executable,
        mkcurve_root=config.microstructure_dki_mkcurve_root,
        force_recompute=not config.resume,
        **dki_exec,
    )


def _microstructure_requested_outputs_complete(
    subject_root: Path,
    subject_id: str,
    *,
    output_root: Optional[Path],
    run_free_water: bool,
    run_noddi: bool,
) -> bool:
    if not _microstructure_dti_complete(subject_root, subject_id, output_root):
        return False
    if run_free_water and not _microstructure_freewater_complete(subject_root, subject_id, output_root):
        return False
    if run_noddi and not _microstructure_noddi_complete(subject_root, subject_id, output_root):
        return False
    return True


def _task_from_result(name: str, result, *, status: Optional[str] = None, reason: str = "") -> ProductTaskRecord:
    # Product result dataclasses expose their generated artifacts as Path
    # fields (for example matrix_path, bundle output_dir, manifest_path, and
    # qc_path).  Preserve those fields in the orchestration record instead of
    # silently emitting outputs={}, while deliberately ignoring arbitrary
    # strings such as commands, backend names, and status messages.
    outputs: dict[str, str | None] = {}
    result_attributes = getattr(result, "__dict__", {})
    if isinstance(result_attributes, dict):
        for key, value in result_attributes.items():
            if key.startswith("_"):
                continue
            if isinstance(value, Path):
                outputs[key] = value.as_posix()

    backend_status = getattr(result, "status", None) or 'completed'
    # A successful process cannot override a failed current QC contract, and
    # an explicit success must never promote a backend's reported failure.
    result_status = (backend_status if backend_status in {'failed', 'partial_failed', 'cancelled'}
                     else status or backend_status)
    result_reason = reason
    if not result_reason and result_status in {"failed", "partial_failed"}:
        result_reason = f"{name} reported {result_status}; inspect its QC record"
    return ProductTaskRecord(
        name=name,
        status=result_status,
        reason=result_reason,
        manifest_path=getattr(result, "manifest_path", None),
        qc_path=getattr(result, "qc_path", None),
        outputs=outputs,
    )


def _path_dict(paths: dict[str, Path | None]) -> dict[str, str | None]:
    return {key: value.as_posix() if isinstance(value, Path) else None for key, value in paths.items()}


def _missing_file_labels(paths: dict[str, Path]) -> list[str]:
    return [label for label, path in paths.items() if not path.is_file()]


def _run_plan_path(layout, run_name: str) -> Path:
    return layout.run_metadata / f"{run_name}_run_plan.json"


def _write_run_plan(plan: RunPlanResult) -> Path:
    plan.run_plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan.run_plan_path.write_text(json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return plan.run_plan_path


def _validate_surface_settings(config: ProductOrchestratorConfig) -> None:
    if config.surface_precision not in ('fp32', 'bf16', 'auto'):
        raise ValueError('surface_precision must be fp32, bf16 or auto.')
    if config.surface_cpu_threads is not None and config.surface_cpu_threads < 1:
        raise ValueError('surface_cpu_threads must be positive.')
    if not math.isfinite(config.surface_max_gpu_gib) or config.surface_max_gpu_gib <= 0:
        raise ValueError('surface_max_gpu_gib must be finite and positive.')


def _validate_tractography_settings(config: ProductOrchestratorConfig) -> None:
    from tractography.wmql_protocol import CATALOG_PRESETS, canonical_wmql_selection
    if config.wmql_atlas_mode not in ('native', 'ddparcel_wm'):
        raise ValueError('Unknown WMQL atlas mode: ' + config.wmql_atlas_mode)
    if config.wmql_atlas_mode != 'native' and config.wmql_query_preset not in CATALOG_PRESETS:
        raise ValueError('Experimental DDParcel WM preparation requires a bundled WMQL catalogue')
    if config.wmql_query_preset in CATALOG_PRESETS:
        canonical_wmql_selection(config.wmql_query_selection, config.wmql_query_preset)
    if config.tractography_backend == 'ukf':
        from tractography.ukf import parameters
        parameters(config.ukf_parameters)
    if config.csd_act_parameters:
        csd_opts = _effective_csd_act_options(config)
        if csd_opts["min_length_mm"] >= csd_opts["max_length_mm"]:
            raise ValueError("CSD/ACT requires min_length_mm < max_length_mm.")
    if config.dti_parameters:
        dti_opts = _effective_dti_tracking_options(config)
        if dti_opts["min_length_mm"] >= dti_opts["max_length_mm"]:
            raise ValueError("DTI requires min_length_mm < max_length_mm.")
    if config.saf_parameters:
        _effective_saf_options(config)
    from tractography.csd import SEEDING_MODES

    if config.mrtrix_random_seed is not None and config.mrtrix_random_seed < 0:
        raise ValueError("mrtrix_random_seed must be >= 0 when set.")
    if isinstance(config.tractcloud_random_seed, bool) or not isinstance(config.tractcloud_random_seed, int) or not 0 <= config.tractcloud_random_seed < 2**32:
        raise ValueError('tractcloud_random_seed must be an integer in [0, 2**32).')
    if config.tractography_seeding not in SEEDING_MODES:
        raise ValueError(f"tractography_seeding must be one of: {', '.join(SEEDING_MODES)}.")
    if not 0.0 <= float(config.ddseg_min_wm_dice) <= 1.0:
        raise ValueError("ddseg_min_wm_dice must be within [0, 1].")


def _with_shared_bundle_resources(config):
    from shared.optional_assets import resolve_wma_atlas_directory, resolve_tractcloud_data_directory
    from tractography.wma_atlases import atlas_definition
    atlas_definition(config.wma_atlas)
    if config.wma_atlas_dir is None and ("wma" in config.targets or
            "bundles" in config.targets and "wma" in _normalize_bundle_backends(config.bundle_backend)):
        atlas = resolve_wma_atlas_directory(asset_root=config.model_assets_dir, atlas_family=config.wma_atlas)
        if atlas is not None:
            config = replace(config, wma_atlas_dir=atlas)
    if config.tractcloud_data_dir is None and ("tractcloud" in config.targets or
            "bundles" in config.targets and "tractcloud" in _normalize_bundle_backends(config.bundle_backend)):
        data = resolve_tractcloud_data_directory(asset_root=config.model_assets_dir)
        if data is not None:
            config = replace(config, tractcloud_data_dir=data)
    return config


def _validate_bundle_tractography_source(config: ProductOrchestratorConfig) -> None:
    source = config.bundle_tractography_backend
    if not source:
        return
    from shared.algorithm_selection import algorithms
    if source not in {'csd_act', 'ukf', 'dti_det'}:
        raise ValueError('Bundle source must be csd_act, ukf, or dti_det; SAF is not a whole-brain tractogram.')
    if source not in algorithms(config.tractography_backend):
        raise ValueError('The bundle source must also be selected as a tractography backend.')
    if config.wma_input_tractography is not None or config.tractcloud_input_tractography is not None:
        raise ValueError('A bundle source backend cannot be combined with explicit WMA or TractCloud input files.')
    if not set(config.targets).intersection({'bundles', 'wma', 'tractcloud'}) or 'tractography' not in config.targets:
        raise ValueError('An explicit bundle source requires both a bundle target and tractography.')


def _uses_multi_tracking_variants(config: ProductOrchestratorConfig) -> tuple[bool, ProductOrchestratorConfig]:
    from shared.algorithm_selection import algorithms
    from shared.multi_tracking import SHARED

    selected_algos = algorithms(config.tractography_backend)
    if len(selected_algos) <= 1:
        if config.tractography_backend != selected_algos[0]:
            config = replace(config, tractography_backend=selected_algos[0])
        return False, config
    targets = _normalize_targets(config)
    if not any(target not in SHARED for target in targets):
        return False, replace(config, tractography_backend=selected_algos[0])
    return True, config


def plan_subject_products(config: ProductOrchestratorConfig, *, write: bool = True) -> RunPlanResult:
    """Build a target-level run plan without executing product algorithms."""

    config = _with_shared_bundle_resources(_with_closure(config))
    _validate_bundle_tractography_source(config)
    config = _with_preprocessing_pe_decision(config)
    use_multi, config = _uses_multi_tracking_variants(config)
    if use_multi:
        from shared.multi_tracking import plan
        return plan(config, write=write)

    if not config.subject_id.strip():
        raise ValueError("subject_id is required.")
    if config.select_streamlines <= 0:
        raise ValueError("select_streamlines must be > 0.")
    if config.dti_min_length_mm < 0 or config.dti_max_length_mm <= config.dti_min_length_mm:
        raise ValueError("DTI streamline lengths require 0 <= dti_min_length_mm < dti_max_length_mm.")
    if config.mrtrix_nthreads is not None and config.mrtrix_nthreads < 0:
        raise ValueError("mrtrix_nthreads must be >= 0 when set.")
    _validate_tractography_settings(config)
    _validate_surface_settings(config)
    from shared.brain_mask import brain_mask_config_from_options, inspect_brain_mask_backend
    mask_backend = inspect_brain_mask_backend(brain_mask_config_from_options(config))
    if config.microstructure_free_water_chunk_size <= 0:
        raise ValueError("microstructure_free_water_chunk_size must be > 0.")
    if config.microstructure_free_water_engine not in {"serial", "joblib", "dask", "ray"}:
        raise ValueError("microstructure_free_water_engine must be one of: serial, joblib, dask, ray.")
    if config.microstructure_free_water_vox_per_chunk is not None and config.microstructure_free_water_vox_per_chunk <= 0:
        raise ValueError("microstructure_free_water_vox_per_chunk must be > 0.")
    if not 0.0 < float(config.microstructure_free_water_max_fraction_for_tissue) < 1.0:
        raise ValueError("microstructure_free_water_max_fraction_for_tissue must be between 0 and 1.")
    if config.tractography_backend not in TRACTOGRAPHY_BACKENDS:
        raise ValueError("tractography_backend must be one of: csd_act, ukf, dti_det, saf.")
    bundle_backends = _normalize_bundle_backends(config.bundle_backend)
    if config.connectome_backend not in {"auto", "python", "mrtrix"}:
        raise ValueError("connectome_backend must be one of: auto, python, mrtrix.")

    targets = _normalize_targets(config)
    selected = set(targets)
    preflight_blocked_targets = {
        target: reason
        for target, reason in (config.preflight_blocked_targets or {}).items()
        if target in selected and reason
    }
    from shared.pipeline import resolve_subject_root_dir
    subject_root = resolve_subject_root_dir(config.subject_root, config.subject_id).expanduser().resolve()
    from shared.convertible_input import find_convertible_input
    from shared.dicom_input import is_dicom_root, converter_path
    convertible = find_convertible_input(subject_root)
    selected_dicom_file = convertible is None and subject_root.is_file() and is_dicom_root(subject_root)
    if convertible is not None:
        subject_root = convertible[2]
    elif selected_dicom_file:
        subject_root = subject_root.parent
    output_root = config.output_root.expanduser().resolve() if config.output_root is not None else None
    layout = subject_layout(subject_root, output_root=output_root)
    run_name = normalize_run_name(config.run_name)
    primary_tractography_backend = _primary_tractography_backend(config)
    raw = _resolve_raw_inputs(subject_root, output_root)
    analysis_inputs = _resolve_analysis_inputs(subject_root, config.subject_id, output_root)
    raw_missing = _missing_file_labels(raw)
    dicom_pending = selected_dicom_file or bool(raw_missing and convertible is None and is_dicom_root(subject_root))
    dicom_error = None
    if dicom_pending:
        try:
            converter_path()
        except FileNotFoundError as exc:
            dicom_error = str(exc)
        raw_missing = ["mask"]
    elif raw_missing and convertible is not None:
        has_conv_mask = "mask_path" in convertible[3] or raw["mask"].is_file()
        raw_missing = [] if has_conv_mask else ["mask"]
    effective_plan_mask_backend = (
        "pnl_cnn" if _resolved_preprocessing_stages(config) is not None else config.brain_mask_backend
    )
    mask_can_be_generated = raw_missing == ["mask"] and mask_backend["available"] and effective_plan_mask_backend != "provided"
    if mask_can_be_generated:
        raw_missing = []
    model_assets_dir = config.model_assets_dir.expanduser().resolve() if config.model_assets_dir is not None else None
    atlas_t2 = config.atlas_t2.expanduser().resolve() if config.atlas_t2 is not None else _default_atlas_t2(model_assets_dir)

    preprocessing_outputs = _preprocessing_outputs(subject_root, config.subject_id, output_root)
    segmentation_outputs = _segmentation_outputs(subject_root, output_root)
    parcellation_outputs = _parcellation_outputs(subject_root, config.subject_id, output_root)
    surface_outputs = _surface_outputs(subject_root, config.subject_id, output_root)
    micro_outputs = _microstructure_dti_outputs(subject_root, config.subject_id, output_root)
    freewater_outputs = _microstructure_freewater_outputs(subject_root, config.subject_id, output_root)
    noddi_outputs = _microstructure_noddi_outputs(subject_root, config.subject_id, output_root)
    postprocess_outputs = _surface_postprocess_outputs(subject_root, config.subject_id, output_root)

    stage_dirs = _run_stage_dirs(layout, run_name, subject_root, output_root)
    csd_dir = stage_dirs["csd_dir"]
    tractogram_dir = stage_dirs["tractogram_dir"]
    dti_tractogram_dir = stage_dirs["dti_tractogram_dir"]
    wmql_dir = stage_dirs["wmql_dir"]
    saf_dir = stage_dirs["saf_dir"]
    wma_dir = stage_dirs["wma_dir"]
    tractcloud_dir = stage_dirs["tractcloud_dir"]
    connectome_dir = stage_dirs["connectome_dir"]
    sift2_connectome_dir = stage_dirs["sift2_connectome_dir"]
    csd_qc = csd_dir / "csd_act_qc.json"
    dti_stem = f"{config.subject_id}-dti-deterministic"
    dti_qc = dti_tractogram_dir / f"{dti_stem}_qc.json"
    dti_manifest = dti_tractogram_dir / f"{dti_stem}_manifest.json"
    csd_opts = _effective_csd_act_options(config)
    csd_tractogram = tractogram_dir / f"{config.subject_id}_csd_act_{csd_opts['algorithm'].lower()}.tck"
    csd_tractogram_trk = csd_tractogram.with_suffix(".trk")
    csd_tractogram_vtk = csd_tractogram.with_suffix(".vtk")
    sift2_weights = csd_tractogram.with_name(f"{csd_tractogram.stem}_sift2_weights.txt")
    dti_tractogram_trk = dti_tractogram_dir / f"{dti_stem}.trk"
    tractogram = csd_tractogram if primary_tractography_backend == "csd_act" else dti_tractogram_trk
    tractogram_trk = csd_tractogram_trk if primary_tractography_backend == "csd_act" else dti_tractogram_trk
    from tractography.ukf import paths as ukf_paths
    ukf_dir = stage_dirs["ukf_dir"]
    ukf_outputs = ukf_paths(config.subject_id, ukf_dir)
    if primary_tractography_backend == 'ukf':
        tractogram, tractogram_trk = ukf_outputs['tractogram'], ukf_outputs['tractogram_trk']
    current_vtk = (tractogram if primary_tractography_backend == 'ukf' else
                   dti_tractogram_trk.with_suffix('.vtk') if primary_tractography_backend == 'dti_det' else
                   csd_tractogram_vtk)
    ukf_cached = primary_tractography_backend != 'ukf' or _ukf_current(config, analysis_inputs, ukf_dir)
    saf_tractogram = saf_dir / "SAF.tck"
    if config.wma_input_tractography is not None:
        wma_input_tractography = _resolve_wma_input_tractography(
            subject_root,
            config.wma_input_tractography,
            output_root=output_root,
        )
    else:
        wma_input_tractography = _resolve_wma_input_tractography(
            subject_root,
            None,
            output_root=output_root,
        )
    wma_on_selected_source = _wma_on_selected_source(config)
    if primary_tractography_backend == 'ukf' and config.wma_input_tractography is None:
        wma_input_tractography = tractogram
    elif config.bundle_tractography_backend or wma_on_selected_source:
        wma_input_tractography = current_vtk
    tractcloud_input_tractography = _resolve_bundle_input_tractography(
        subject_root,
        config.tractcloud_input_tractography,
        output_root=output_root,
        run_name=run_name,
        current_run_tractography=current_vtk,
        require_current_run=True,
        allow_planned_current_run=True,
    )
    segmentation = _resolve_segmentation(subject_root, output_root)
    parcellation = _resolve_parcellation(subject_root, config.subject_id, output_root)

    items: list[RunPlanItem] = []
    available: dict[str, bool] = {}

    def target_completed(target: str) -> bool:
        if target == "preprocessing":
            return _preprocessing_complete(subject_root, config.subject_id, output_root, config=config)
        if target == "segmentation":
            return _segmentation_complete(subject_root, output_root)
        if target == "parcellation":
            return _parcellation_complete(subject_root, config.subject_id, output_root)
        if target == "surface":
            return _surface_complete(subject_root, config.subject_id, output_root, config=config)
        if target == "surface_postprocess":
            if config.postprocess_force:
                return False
            return _surface_postprocess_complete(
                subject_root,
                config.subject_id,
                output_root,
                mode=config.postprocess_mode,
                native_dir=_resolve_optional_path(config.postprocess_native_dir),
                atlases=config.postprocess_atlases,
                runtime=_resolve_optional_path(config.postprocess_runtime),
                freesurfer_home=_resolve_optional_path(config.postprocess_freesurfer_home),
            )
        if target == "microstructure":
            return _microstructure_dti_complete(subject_root, config.subject_id, output_root, fit_method=config.microstructure_fit_method)
        if target == "microstructure_freewater":
            return _microstructure_freewater_complete(subject_root, config.subject_id, output_root, config=config)
        if target == "microstructure_noddi":
            return _microstructure_noddi_complete(subject_root, config.subject_id, output_root, config=config)
        if target == "microstructure_dki":
            from microstructure.dki import dki_outputs_current
            return dki_outputs_current(_dki_config(config, analysis_inputs))
        if target == "microstructure_ifw":
            return _microstructure_ifw_complete(config, analysis_inputs)
        if target == "tractography":
            if primary_tractography_backend == 'ukf':
                return ukf_cached
            if primary_tractography_backend == "csd_act":
                return (
                    _csd_act_complete(
                        csd_qc,
                        csd_dir / "csd_act_manifest.json",
                        csd_tractogram,
                        csd_tractogram_trk,
                        csd_tractogram_vtk,
                        sift2_weights,
                        analysis_inputs,
                        allow_ddseg_only=config.allow_act_ddseg_only,
                        use_sift2=bool(csd_opts["use_sift2"]),
                    )
                    and (not config.csd_act_parameters or _csd_bundle_parameters_current(config, csd_dir / "csd_act_manifest.json"))
                )
            return (_qc_completed(dti_qc) and tractogram_trk.is_file()
                    and _dti_tracking_frame_current(dti_manifest, analysis_inputs)
                    and (not config.dti_parameters or _dti_bundle_source_current(config, dti_manifest, analysis_inputs)))
        if target == "bundles":
            return _wmql_complete(
                wmql_dir / "wmql_qc.json",
                query_preset=config.wmql_query_preset,
                query_selection=config.wmql_query_selection,
                atlas_mode=config.wmql_atlas_mode,
                input_tractography=tractogram_trk,
                parcellation=parcellation,
            )
        if target == "saf":
            fod_candidate = csd_dir / f"{config.subject_id}_wmfod_norm.mif"
            fod_path = fod_candidate if fod_candidate.is_file() else csd_dir / f"{config.subject_id}_wmfod.mif"
            fs_dir = _resolve_optional_path(config.saf_fs_dir) or _surface_postprocess_saf_fs_dir(
                subject_root,
                config.subject_id,
                output_root,
            )
            return _saf_complete(saf_dir, fod_path=fod_path, fs_dir=fs_dir, config=config)
        if target == "wma":
            return _wma_complete(
                wma_dir,
                input_tractography=wma_input_tractography,
                atlas_dir=config.wma_atlas_dir,
                atlas_family=config.wma_atlas,
                wma_root=config.wma_root,
                export_diffusion_measures=config.wma_export_diffusion_measures,
            )
        if target == "tractcloud":
            return _tractcloud_complete(
                tractcloud_dir,
                input_tractography=tractcloud_input_tractography,
                random_seed=config.tractcloud_random_seed,
                config=config,
            )
        if target == "connectome":
            run_fc, run_s2 = _resolved_connectome_flags(config, primary_tractography_backend)
            connectome_stem = f"{config.subject_id}-connectome-streamline_count"
            fc_done = _connectome_complete(
                connectome_dir / f"{connectome_stem}_qc.json",
                connectome_dir / f"{connectome_stem}.csv",
                connectome_dir / f"{config.subject_id}-connectome-nodes.tsv",
                manifest_path=connectome_dir / f"{connectome_stem}_manifest.json",
                tractography=tractogram,
                parcellation=parcellation,
                backend=config.connectome_backend,
                compress_mrtrix_dense=config.connectome_compress_mrtrix_dense,
            )
            if config.connectome_metrics is None or not str(config.connectome_metrics).strip():
                return fc_done
            sift2_stem = f"{config.subject_id}-connectome-sift2_weighted_streamline_count"
            sift2_valid = _sift2_weights_current(
                sift2_weights,
                csd_tractogram,
                csd_dir / "csd_act_manifest.json",
                csd_qc,
                use_sift2=bool(csd_opts["use_sift2"]),
            )
            s2_done = sift2_valid and _connectome_complete(
                sift2_connectome_dir / f"{sift2_stem}_qc.json",
                sift2_connectome_dir / f"{sift2_stem}.csv",
                sift2_connectome_dir / f"{config.subject_id}-connectome-nodes.tsv",
                manifest_path=sift2_connectome_dir / f"{sift2_stem}_manifest.json",
                tractography=tractogram,
                parcellation=parcellation,
                sift2_weights=sift2_weights,
                backend=config.connectome_backend,
                compress_mrtrix_dense=config.connectome_compress_mrtrix_dense,
                metric="sift2_weighted_streamline_count",
            )
            return (not run_fc or fc_done) and (not run_s2 or s2_done)
        return False

    def add(
        target: str,
        status: str,
        reason: str = "",
        reason_category: str = "",
        *,
        inputs: dict[str, Path | None] | None = None,
        outputs: dict[str, Path | None] | None = None,
        dependencies: dict[str, str | None] | None = None,
        provides: bool = True,
    ) -> None:
        item = RunPlanItem(
            target=target,
            task_name=_task_name_for_target(target, config),
            status=status,
            reason=reason,
            reason_category=reason_category,
            runnable=status != "blocked",
            will_run=status == "will_run",
            reused=status == "skipped",
            inputs=_path_dict(inputs or {}),
            outputs=_path_dict(outputs or {}),
            dependencies=dependencies or {},
            requested=target not in config.target_required_by,
            required_by=tuple(config.target_required_by.get(target, ())),
        )
        items.append(item)
        available[target] = provides and status in {"will_run", "skipped"}

    def raw_input_block(target: str, outputs: dict[str, Path | None] | None = None) -> bool:
        if raw_missing:
            if raw_missing == ["mask"] and not mask_backend["available"]:
                add(target, "blocked", mask_failure_message(
                    f"brain mask backend {config.brain_mask_backend} unavailable ("
                    + ", ".join(mask_backend["missing_required"]) + ")"), "environment", inputs=raw,
                    outputs=outputs, provides=False)
                return True
            add(
                target,
                "blocked",
                "missing raw input: " + ", ".join(raw_missing),
                "data",
                inputs=raw,
                outputs=outputs,
                provides=False,
            )
            return True
        return False

    for target in targets:
        if dicom_error:
            add(target, "blocked", dicom_error, "environment", inputs=raw, provides=False)
            continue
        if target in preflight_blocked_targets and not target_completed(target):
            add(
                target,
                "blocked",
                preflight_blocked_targets[target],
                "environment",
                provides=False,
            )
            continue

        if config.preprocessing_pe_block and target in _dwi_targets(config) and target != "preprocessing":
            # F3: the same targets execute blocks when preprocessing has no PE direction.
            add(target, "blocked", "Not run: preprocessing is blocked. " + config.preprocessing_pe_block,
                "phase_encoding", provides=False)
            continue

        if target == "validation":
            add(
                target,
                "will_run",
                "validate subject inputs and write QC report",
                "runnable",
                inputs=raw,
                outputs={"report": layout.run_metadata / "validation" / f"{config.subject_id}_input_validation.json"},
                provides=False,
            )
            continue

        if target == "preprocessing":
            if config.resume and _preprocessing_complete(subject_root, config.subject_id, output_root, config=config):
                add(target, "skipped", "completed outputs found", "reuse", inputs=raw, outputs=preprocessing_outputs)
            elif not raw_input_block(target, preprocessing_outputs):
                if config.preprocessing_pe_block:  # W2b rule 4: no direction, no run (decided once, F3)
                    add(target, "blocked", config.preprocessing_pe_block, "phase_encoding", inputs=raw,
                        outputs=preprocessing_outputs, provides=False)
                else:
                    add(target, "will_run", "ready to run DWI preprocessing", "runnable", inputs=raw, outputs=preprocessing_outputs)
            continue

        if target == "segmentation":
            if config.resume and _segmentation_complete(subject_root, output_root):
                add(target, "skipped", "completed outputs found", "reuse", inputs=raw, outputs=segmentation_outputs)
            elif weights_reason := _incomplete_weights_reason("segmentation/weights", model_assets_dir):  # LE-2
                add(target, "blocked", weights_reason, "data", inputs=raw, outputs=segmentation_outputs, provides=False)
            elif not raw_input_block(target, segmentation_outputs):
                add(target, "will_run", "ready to run DDSeg", "runnable", inputs=raw, outputs=segmentation_outputs)
            continue

        if target == "parcellation":
            if config.resume and _parcellation_complete(subject_root, config.subject_id, output_root):
                add(target, "skipped", "completed outputs found", "reuse", inputs=raw, outputs=parcellation_outputs)
            elif not atlas_t2.is_file():
                add(
                    target,
                    "blocked",
                    f"missing atlas T2: {atlas_t2}",
                    "data",
                    inputs={**raw, "atlas_t2": atlas_t2},
                    outputs=parcellation_outputs,
                    provides=False,
                )
            elif weights_reason := _incomplete_weights_reason("parcellation/weights", model_assets_dir):  # LE-2
                add(target, "blocked", weights_reason, "data", inputs={**raw, "atlas_t2": atlas_t2}, outputs=parcellation_outputs, provides=False)
            elif not raw_input_block(target, parcellation_outputs):
                add(target, "will_run", "ready to run DDParcel", "runnable", inputs={**raw, "atlas_t2": atlas_t2}, outputs=parcellation_outputs)
            continue

        if target == "surface":
            if config.resume and _surface_complete(subject_root, config.subject_id, output_root, config=config):
                add(target, "skipped", "completed outputs found", "reuse", inputs=raw, outputs=surface_outputs)
            elif not raw_input_block(target, surface_outputs):
                gpu_action, gpu_message = _surface_gpu_decision(config, planning=True)  # LE-3: before the shared DTI fit and registration
                if gpu_action == "block":
                    add(target, "blocked", gpu_message, "environment", inputs=raw, outputs=surface_outputs, provides=False)
                else:
                    add(target, "will_run",
                        "ready to run DDSurfer surface" if gpu_action == "ok" else "ready to run DDSurfer surface on CPU: " + gpu_message,
                        "runnable", inputs=raw, outputs=surface_outputs)
            continue

        if target == "surface_postprocess":
            explicit_native_dir = _resolve_optional_path(config.postprocess_native_dir)
            explicit_mri_dir = _resolve_optional_path(config.postprocess_mri_dir)
            native_dir = explicit_native_dir or _surface_postprocess_native_dir(
                subject_root,
                config.subject_id,
                output_root,
            )
            mri_dir = explicit_mri_dir or _ddparcel_stage_dir(layout)
            if not mri_dir.is_dir():
                mri_dir = layout.anatomy_input_dir("ddparcel")
            native_ready = _surface_postprocess_native_ready(native_dir, config.subject_id, config.postprocess_mode)
            wmparc_path = _surface_postprocess_wmparc_path(config.subject_id, mri_dir)
            native_will_run = explicit_native_dir is None and available.get("surface", False)
            parcellation_will_run = explicit_mri_dir is None and available.get("parcellation", False)
            current_backend = config.postprocess_backend_root is None and (
                native_will_run or (native_dir / 'lh.white.obj').is_file() or (native_dir / 'rh.white.obj').is_file())
            dependencies = {
                "surface": "available" if native_ready else "will_run" if native_will_run else "missing",
                "parcellation": 'not_required' if current_backend else "available" if wmparc_path else "will_run" if parcellation_will_run else "missing",
            }
            if config.resume and not config.postprocess_force and _surface_postprocess_complete(
                subject_root,
                config.subject_id,
                output_root,
                mode=config.postprocess_mode,
                native_dir=explicit_native_dir,
                atlases=config.postprocess_atlases,
                runtime=_resolve_optional_path(config.postprocess_runtime),
                freesurfer_home=_resolve_optional_path(config.postprocess_freesurfer_home),
            ):
                add(target, "skipped", "completed outputs found", "reuse", outputs=postprocess_outputs)
            elif explicit_native_dir is not None and not explicit_native_dir.is_dir():
                add(target, "blocked", "invalid explicit postprocess inputs: postprocess_native_dir", "data", inputs={"native_dir": native_dir}, outputs=postprocess_outputs, provides=False)
            elif explicit_mri_dir is not None and not explicit_mri_dir.is_dir():
                add(target, "blocked", "invalid explicit postprocess inputs: postprocess_mri_dir", "data", inputs={"mri_dir": mri_dir}, outputs=postprocess_outputs, provides=False)
            elif not native_ready and not native_will_run:
                add(
                    target,
                    "blocked",
                    "missing DDSurfer *_orig.stl inputs; select Surface or provide postprocess_native_dir",
                    "upstream",
                    inputs={"native_dir": native_dir, "mri_dir": mri_dir, "wmparc": wmparc_path},
                    outputs=postprocess_outputs,
                    dependencies=dependencies,
                    provides=False,
                )
            elif not current_backend and wmparc_path is None and not parcellation_will_run:
                add(
                    target,
                    "blocked",
                    "missing DDSurfer wmparc input; select Parcellation or provide postprocess_mri_dir",
                    "upstream",
                    inputs={"native_dir": native_dir, "mri_dir": mri_dir, "wmparc": wmparc_path},
                    outputs=postprocess_outputs,
                    dependencies=dependencies,
                    provides=False,
                )
            else:
                add(
                    target,
                    "will_run",
                    "ready to run DDSurfer postprocess",
                    "runnable",
                    inputs={"native_dir": native_dir, "mri_dir": mri_dir, "wmparc": wmparc_path},
                    outputs=postprocess_outputs,
                    dependencies=dependencies,
                )
            continue

        if target == "microstructure":
            outputs = {**micro_outputs}
            if config.resume and _microstructure_dti_complete(subject_root, config.subject_id, output_root, fit_method=config.microstructure_fit_method):
                add(target, "skipped", "completed DTI microstructure outputs found", "reuse", inputs=analysis_inputs, outputs=outputs)
            elif not raw_input_block(target, outputs):
                add(target, "will_run", "ready to run Microstructure DTI", "runnable", inputs=analysis_inputs, outputs=outputs, dependencies={"parcellation": "optional ROI stats"})
            continue

        if target == "microstructure_freewater":
            dti_ready = _microstructure_dti_complete(subject_root, config.subject_id, output_root) or available.get("microstructure", False)
            if config.resume and _microstructure_freewater_complete(subject_root, config.subject_id, output_root, config=config):
                add(target, "skipped", "completed Free Water outputs found", "reuse", inputs=analysis_inputs, outputs=freewater_outputs, dependencies={"microstructure": "available" if dti_ready else None})
            elif not dti_ready:
                add(target, "blocked", _upstream_reason(selected, "microstructure", "missing Microstructure DTI outputs; select microstructure or provide existing output"), "upstream", inputs=raw, outputs=freewater_outputs, dependencies={"microstructure": "missing"}, provides=False)
            elif fw_ineligible := _free_water_ineligible(analysis_inputs):  # T-N3: read the b-values once
                add(target, "blocked", fw_ineligible, "acquisition_or_backend", inputs=analysis_inputs, outputs=freewater_outputs, provides=False)
            elif not raw_input_block(target, freewater_outputs):
                add(target, "will_run", "ready to run Microstructure Free Water", "runnable", inputs=analysis_inputs, outputs=freewater_outputs, dependencies={"microstructure": "available" if _microstructure_dti_complete(subject_root, config.subject_id, output_root) else "will_run"})
            continue

        if target == "microstructure_noddi":
            dti_ready = _microstructure_dti_complete(subject_root, config.subject_id, output_root) or available.get("microstructure", False)
            if config.resume and _microstructure_noddi_complete(subject_root, config.subject_id, output_root, config=config):
                add(target, "skipped", "completed NODDI outputs found", "reuse", inputs=analysis_inputs, outputs=noddi_outputs, dependencies={"microstructure": "available" if dti_ready else None})
            elif not dti_ready:
                add(target, "blocked", _upstream_reason(selected, "microstructure", "missing Microstructure DTI outputs; select microstructure or provide existing output"), "upstream", inputs=raw, outputs=noddi_outputs, dependencies={"microstructure": "missing"}, provides=False)
            elif noddi_ineligible := _noddi_ineligible(analysis_inputs):  # LE-1: fail before the hours of earlier stages
                add(target, "blocked", noddi_ineligible, "acquisition_or_backend", inputs=analysis_inputs, outputs=noddi_outputs, provides=False)
            elif not raw_input_block(target, noddi_outputs):
                add(target, "will_run", "ready to run Microstructure NODDI", "runnable", inputs=analysis_inputs, outputs=noddi_outputs, dependencies={"microstructure": "available" if _microstructure_dti_complete(subject_root, config.subject_id, output_root) else "will_run"})
            continue

        if target == "microstructure_dki":
            from microstructure.dki import dki_output_paths, dki_outputs_current, inspect_dki_inputs

            dki_config = _dki_config(config, analysis_inputs)
            outputs = dki_output_paths(config.subject_id, dki_config.output_dir)
            if raw_input_block(target, outputs):
                continue
            # Planning checks protocol metadata, never fits or generates a mask.
            inspection = inspect_dki_inputs(dki_config, require_mask=False)
            if not inspection["eligible"]:
                add(target, "blocked", "; ".join(inspection["reasons"]), "acquisition_or_backend",
                    inputs=analysis_inputs, outputs=outputs, provides=False)
            elif config.resume and dki_outputs_current(dki_config):
                add(target, "skipped", "matching completed DKI outputs found", "reuse",
                    inputs=analysis_inputs, outputs=outputs)
            else:
                add(target, "will_run", "eligible multi-shell DKI; final mask checked before fitting", "runnable",
                    inputs=analysis_inputs, outputs=outputs)
            continue

        if target == "microstructure_ifw":
            from microstructure.ifw import IfwBlocked, resolve_echo_time

            outputs = _microstructure_ifw_outputs(subject_root, config.subject_id, output_root)
            if raw_input_block(target, outputs):
                continue
            fw_ready = available.get("microstructure_freewater", False) or _microstructure_freewater_complete(
                subject_root, config.subject_id, output_root, config=config)
            seg_ready = available.get("segmentation", False) or _segmentation_complete(subject_root, output_root)
            ineligible = _free_water_ineligible(analysis_inputs)
            ifw_config = _ifw_config(config, analysis_inputs)
            echo_error = ""
            try:
                resolve_echo_time(ifw_config.echo_time_ms, ifw_config.dwi_sidecar_path)
            except IfwBlocked as exc:
                echo_error = str(exc)
            if not fw_ready or not seg_ready:
                add(target, "blocked", "iFW needs the Free Water fraction and the DDSeg CSF map; select both or provide existing outputs",
                    "upstream", inputs=analysis_inputs, outputs=outputs, provides=False)
            elif ineligible:
                add(target, "blocked", ineligible, "acquisition_or_backend", inputs=analysis_inputs, outputs=outputs, provides=False)
            elif echo_error:
                add(target, "blocked", echo_error, "acquisition_or_backend", inputs=analysis_inputs, outputs=outputs, provides=False)
            elif config.resume and _microstructure_ifw_complete(config, analysis_inputs) and not any(
                    item.target == "microstructure_freewater" and item.status == "will_run" for item in items):
                add(target, "skipped", "matching completed iFW outputs found", "reuse", inputs=analysis_inputs, outputs=outputs)
            else:
                fw_reruns = any(item.target == "microstructure_freewater" and item.status == "will_run" for item in items)
                add(target, "will_run",
                    "Free Water will re-run, so iFW will re-run on the new fraction" if fw_reruns else "ready to run iFW",
                    "runnable", inputs=analysis_inputs, outputs=outputs)
            continue

        if target == "tractography":
            if primary_tractography_backend == 'ukf':
                from tractography.ukf import resolve_executable
                if config.resume and ukf_cached:
                    add(target, 'skipped', 'matching official UKF outputs found', 'reuse', outputs=ukf_outputs)
                elif not raw_input_block(target, ukf_outputs):
                    try:
                        resolve_executable(config.ukf_executable)
                    except (OSError, RuntimeError) as exc:
                        add(target, 'blocked', str(exc), 'environment', outputs=ukf_outputs, provides=False)
                    else:
                        add(target, 'will_run', 'official UKF CLI; explicit author defaults/overrides', 'runnable',
                            inputs=analysis_inputs, outputs=ukf_outputs)
                continue
            tractography_qc = csd_qc if primary_tractography_backend == "csd_act" else dti_qc
            tractography_outputs = {
                "tractogram": tractogram,
                "tractogram_trk": tractogram_trk,
                "tractogram_vtk": current_vtk,
                "qc": tractography_qc,
                "manifest": csd_dir / "csd_act_manifest.json" if primary_tractography_backend == "csd_act" else dti_manifest,
            }
            complete = config.resume and (
                _csd_act_complete(
                    csd_qc,
                    csd_dir / "csd_act_manifest.json",
                    csd_tractogram,
                    csd_tractogram_trk,
                    csd_tractogram_vtk,
                    sift2_weights,
                    analysis_inputs,
                    allow_ddseg_only=config.allow_act_ddseg_only,
                    use_sift2=bool(csd_opts["use_sift2"]),
                )
                and (not (config.bundle_tractography_backend or config.csd_act_parameters)
                     or _csd_bundle_parameters_current(config, csd_dir / 'csd_act_manifest.json'))
                if primary_tractography_backend == "csd_act"
                else _qc_completed(tractography_qc) and tractogram_trk.is_file()
                and _dti_tracking_frame_current(dti_manifest, analysis_inputs)
                and (not (config.bundle_tractography_backend or config.dti_parameters)
                     or (_dti_bundle_source_current(config, dti_manifest, analysis_inputs)
                         and _dti_bundle_qc_acceptable(config, dti_qc, tractogram_trk)))
            )
            segmentation_ready = segmentation is not None or available.get("segmentation", False)
            if complete:
                add(target, "skipped", "completed outputs found", "reuse", inputs=analysis_inputs, outputs=tractography_outputs, dependencies={"segmentation": "available" if segmentation_ready else None})
            elif raw_input_block(target, tractography_outputs):
                pass
            elif primary_tractography_backend == "csd_act" and not segmentation_ready:
                add(target, "blocked", _upstream_reason(selected, "segmentation", "missing DDSeg segmentation; select segmentation or provide existing output"), "upstream", inputs=raw, outputs=tractography_outputs, dependencies={"segmentation": "missing"}, provides=False)
            elif (primary_tractography_backend == "csd_act" and not config.allow_act_ddseg_only
                  and parcellation is None and not available.get("parcellation", False)):
                add(target, "blocked", _upstream_reason(selected, "parcellation", "missing DDParcel anatomical labels for ACT; select parcellation or provide existing output"), "upstream", inputs=raw, outputs=tractography_outputs, dependencies={"parcellation": "missing"}, provides=False)
            else:
                add(target, "will_run", f"ready to run tractography backend {config.tractography_backend}", "runnable", inputs=analysis_inputs, outputs=tractography_outputs, dependencies={"segmentation": "available" if segmentation is not None else ("will_run" if available.get("segmentation", False) else None)})
            continue

        if target == "bundles":
            wmql_outputs = {"qc": wmql_dir / "wmql_qc.json", "manifest": wmql_dir / "wmql_manifest.json", "bundle_dir": wmql_dir}
            parcellation_ready = parcellation is not None or available.get("parcellation", False)
            tractogram_ready = (available.get('tractography', False) if primary_tractography_backend == 'ukf'
                                else tractogram_trk.is_file() or available.get("tractography", False))
            if config.bundle_tractography_backend:
                tractogram_ready = available.get('tractography', False)
            source_reused = any(item.target == 'tractography' and item.status == 'skipped' for item in items)
            if config.resume and ukf_cached and (not config.bundle_tractography_backend or source_reused) and _wmql_complete(
                wmql_outputs["qc"],
                query_preset=config.wmql_query_preset,
                query_selection=config.wmql_query_selection,
                atlas_mode=config.wmql_atlas_mode,
                manifest_path=wmql_outputs["manifest"],
                input_tractography=tractogram_trk,
                parcellation=parcellation,
            ):
                add(target, "skipped", "completed outputs found", "reuse", outputs=wmql_outputs, dependencies={"parcellation": "available", "tractogram": "available"})
            elif not parcellation_ready:
                add(target, "blocked", _upstream_reason(selected, "parcellation", "missing parcellation; select parcellation or provide existing output"), "upstream", outputs=wmql_outputs, dependencies={"parcellation": "missing"}, provides=False)
            elif not tractogram_ready:
                add(target, "blocked", _upstream_reason(selected, "tractography", "missing TRK tractogram; select tractography or provide existing output"), "upstream", outputs=wmql_outputs, dependencies={"tractogram": "missing"}, provides=False)
            else:
                add(target, "will_run", "ready to run WMQL bundles", "runnable", inputs={"tractogram_trk": tractogram_trk, "parcellation": parcellation}, outputs=wmql_outputs, dependencies={"parcellation": "available" if parcellation is not None else "will_run", "tractogram": "available" if tractogram_trk.is_file() else "will_run"})
            continue

        if target == "saf":
            saf_outputs = {"tractogram": saf_tractogram, "tractogram_vtk": saf_dir / "SAF.vtk", "qc": saf_dir / "saf_qc.json", "manifest": saf_dir / "saf_manifest.json"}
            fod_candidate = csd_dir / f"{config.subject_id}_wmfod_norm.mif"
            fod_path = fod_candidate if fod_candidate.is_file() else (csd_dir / f"{config.subject_id}_wmfod.mif")
            fs_dir = _resolve_optional_path(config.saf_fs_dir) or _surface_postprocess_saf_fs_dir(subject_root, config.subject_id, output_root)
            if config.resume and _saf_complete(saf_dir, fod_path=fod_path, fs_dir=fs_dir, config=config):
                add(target, "skipped", "completed outputs found", "reuse", outputs=saf_outputs)
            else:
                fod_will_run = (
                    primary_tractography_backend == "csd_act"
                    and "tractography" in selected
                    and available.get("tractography", False)
                )
                if fs_dir is None and not available.get("surface_postprocess", False):
                    add(target, "blocked", "missing --saf-fs-dir or completed DDSurfer postprocess outputs", "upstream", outputs=saf_outputs, provides=False)
                elif not fod_path.is_file() and not fod_will_run:
                    add(target, "blocked", "missing CSD FOD output for SAF", "upstream", outputs=saf_outputs, dependencies={"fod": "missing"}, provides=False)
                else:
                    add(target, "will_run", "ready to run SAF", "runnable", inputs={"fs_dir": fs_dir, "fod": fod_path}, outputs=saf_outputs, dependencies={"surface_postprocess": "available" if fs_dir else "will_run", "fod": "available" if fod_path.is_file() else "will_run:tractography.csd_act"})
            continue

        if target == "wma":
            wma_outputs = {"qc": wma_dir / "wma_org_atlas_qc.json", "manifest": wma_dir / "wma_org_atlas_manifest.json", "output_dir": wma_dir}
            wma_input_available = bool(
                wma_input_tractography is not None and wma_input_tractography.is_file()
            )
            wma_input_will_run = (primary_tractography_backend == 'ukf' and
                                 config.wma_input_tractography is None and available.get('tractography', False))
            if primary_tractography_backend == 'ukf' and config.wma_input_tractography is None:
                wma_input_available = ukf_cached
            if config.bundle_tractography_backend:
                wma_input_available = False
                wma_input_will_run = available.get('tractography', False)
            elif wma_on_selected_source:
                # Batch 2 item 5: the chosen CSD/ACT or DTI tractogram of this run (DTI is converted to VTK first).
                wma_input_available = current_vtk.is_file()
                wma_input_will_run = bool(available.get('tractography', False) or (
                    primary_tractography_backend == 'dti_det' and _qc_completed(dti_qc) and tractogram_trk.is_file()))
            if (
                config.resume
                and (ukf_cached or config.wma_input_tractography is not None)
                and (not config.bundle_tractography_backend or any(item.target == 'tractography' and item.status == 'skipped' for item in items))
                and _wma_complete(
                    wma_dir,
                    input_tractography=wma_input_tractography,
                    atlas_dir=config.wma_atlas_dir,
                    atlas_family=config.wma_atlas,
                    wma_root=config.wma_root,
                    export_diffusion_measures=config.wma_export_diffusion_measures,
                )
            ):
                add(target, "skipped", "completed outputs found", "reuse", outputs=wma_outputs)
            elif not wma_input_available and not wma_input_will_run:
                add(
                    target,
                    "blocked",
                    "Select UKF in Advanced settings for automatic UKF-to-WMA tracking, or optionally provide an existing WMA-compatible input; CSD is not silently substituted",
                    "data",
                    outputs=wma_outputs,
                    provides=False,
                )
            elif (
                wma_input_tractography is not None
                and wma_input_tractography.suffix.lower() == ".tck"
                and _resolve_mrtrix_command("tckconvert", config.mrtrix_bin_dir) is None
            ):
                add(
                    target,
                    "blocked",
                    "TCK input requires MRtrix3 tckconvert",
                    "environment",
                    inputs={"input_tractography": wma_input_tractography},
                    outputs=wma_outputs,
                    provides=False,
                )
            elif config.wma_atlas_dir is None:
                add(target, "blocked", "missing --wma-atlas-dir", "data", inputs={"input_tractography": wma_input_tractography}, outputs=wma_outputs, provides=False)
            else:
                add(
                    target,
                    "will_run",
                    "ready to run WMA " + config.wma_atlas + " atlas",
                    "runnable",
                    inputs={"input_tractography": wma_input_tractography, "atlas_dir": config.wma_atlas_dir},
                    outputs=wma_outputs,
                    dependencies={
                        "input_tractography": "available" if wma_input_available else "will_run:tractography"
                    },
                )
            continue

        if target == "tractcloud":
            tractcloud_outputs = {"qc": tractcloud_dir / "tractcloud_qc.json", "manifest": tractcloud_dir / "tractcloud_manifest.json", "output_dir": tractcloud_dir}
            tractcloud_input_available = bool(
                tractcloud_input_tractography is not None and tractcloud_input_tractography.is_file()
            )
            tractcloud_input_will_run = bool(
                tractcloud_input_tractography == current_vtk
                and (available.get("tractography", False) or
                     (primary_tractography_backend == 'dti_det' and _qc_completed(dti_qc)
                      and tractogram_trk.is_file() and _dti_tracking_frame_current(dti_manifest, analysis_inputs)))
            )
            if config.bundle_tractography_backend:
                tractcloud_input_available = False
                tractcloud_input_will_run = available.get('tractography', False)
            if config.resume and (ukf_cached or config.tractcloud_input_tractography is not None) and (not config.bundle_tractography_backend or any(item.target == 'tractography' and item.status == 'skipped' for item in items)) and _tractcloud_complete(
                tractcloud_dir,
                input_tractography=tractcloud_input_tractography,
                random_seed=config.tractcloud_random_seed,
                config=config,
            ):
                add(target, "skipped", "completed outputs found", "reuse", outputs=tractcloud_outputs)
            elif not tractcloud_input_available and not tractcloud_input_will_run:
                add(target, "blocked", "missing whole-brain VTK/VTP tractography for TractCloud", "data", outputs=tractcloud_outputs, provides=False)
            else:
                add(target, "will_run", "ready to run TractCloud; same-run VTK is prepared automatically", "runnable", inputs={"input_tractography": tractcloud_input_tractography}, outputs=tractcloud_outputs, dependencies={"input_tractography": "available" if tractcloud_input_available else "will_run:tractography." + primary_tractography_backend})
            continue

        if target == "connectome":
            run_fc, run_s2 = _resolved_connectome_flags(config, primary_tractography_backend)
            sift2_only = run_s2 and not run_fc
            if sift2_only:
                sift2_stem = f"{config.subject_id}-connectome-sift2_weighted_streamline_count"
                conn_qc = sift2_connectome_dir / f"{sift2_stem}_qc.json"
                conn_matrix = sift2_connectome_dir / f"{sift2_stem}.csv"
                conn_nodes = sift2_connectome_dir / f"{config.subject_id}-connectome-nodes.tsv"
                conn_outputs = {
                    "qc": conn_qc,
                    "manifest": sift2_connectome_dir / f"{sift2_stem}_manifest.json",
                    "matrix": conn_matrix,
                    "nodes": conn_nodes,
                    "output_dir": sift2_connectome_dir,
                    "sift2_output_dir": sift2_connectome_dir,
                }
            else:
                conn_qc = connectome_dir / f"{config.subject_id}-connectome-streamline_count_qc.json"
                conn_matrix = connectome_dir / f"{config.subject_id}-connectome-streamline_count.csv"
                conn_nodes = connectome_dir / f"{config.subject_id}-connectome-nodes.tsv"
                conn_outputs = {
                    "qc": conn_qc,
                    "manifest": connectome_dir / f"{config.subject_id}-connectome-streamline_count_manifest.json",
                    "matrix": conn_matrix,
                    "nodes": conn_nodes,
                    "output_dir": connectome_dir,
                    "sift2_output_dir": sift2_connectome_dir if run_s2 else None,
                }
            parcellation_ready = parcellation is not None or available.get("parcellation", False)
            tractogram_ready = (available.get('tractography', False) if primary_tractography_backend == 'ukf'
                                else tractogram.is_file() or available.get("tractography", False))
            if config.resume and ukf_cached and target_completed("connectome"):
                add(target, "skipped", "completed outputs found", "reuse", outputs=conn_outputs)
            elif not parcellation_ready:
                add(target, "blocked", _upstream_reason(selected, "parcellation", "missing parcellation; select parcellation or provide existing output"), "upstream", outputs=conn_outputs, dependencies={"parcellation": "missing"}, provides=False)
            elif not tractogram_ready:
                add(target, "blocked", _upstream_reason(selected, "tractography", "missing tractogram; select tractography or provide existing output"), "upstream", outputs=conn_outputs, dependencies={"tractogram": "missing"}, provides=False)
            elif primary_tractography_backend != "csd_act" and config.connectome_backend == "mrtrix":
                add(target, "blocked", "UKF/DTI tractography currently supports python connectome backend only", "configuration", outputs=conn_outputs, provides=False)
            else:
                sift2_invalid_reason = (
                    _sift2_weights_invalid_reason(
                        sift2_weights,
                        csd_tractogram,
                        csd_dir / "csd_act_manifest.json",
                        csd_qc,
                        use_sift2=bool(csd_opts["use_sift2"]),
                    )
                    if primary_tractography_backend == "csd_act"
                    else "SIFT2 requires CSD/ACT tractography"
                )
                sift2_valid = sift2_invalid_reason is None
                tractography_will_run = any(item.target == "tractography" and item.will_run for item in items)
                if (
                    sift2_only
                    and primary_tractography_backend == "csd_act"
                    and not sift2_valid
                    and not (tractography_will_run and bool(csd_opts["use_sift2"]))
                ):
                    add(
                        target,
                        "blocked",
                        sift2_invalid_reason or "SIFT2 weights do not match current tractogram",
                        "configuration" if not bool(csd_opts["use_sift2"]) else "upstream",
                        inputs={"tractogram": tractogram, "parcellation": parcellation, "sift2_weights": None},
                        outputs=conn_outputs,
                        dependencies={"parcellation": "available" if parcellation is not None else "will_run", "tractogram": "available" if tractogram.is_file() else "will_run"},
                        provides=False,
                    )
                else:
                    add(
                        target,
                        "will_run",
                        "ready to run connectome",
                        "runnable",
                        inputs={"tractogram": tractogram, "parcellation": parcellation, "sift2_weights": sift2_weights if sift2_valid else None},
                        outputs=conn_outputs,
                        dependencies={"parcellation": "available" if parcellation is not None else "will_run", "tractogram": "available" if tractogram.is_file() else "will_run"},
                    )
            continue

    plan_warnings: list[str] = []
    will_run_targets = [item.target for item in items if item.will_run]
    disk_warning = _disk_space_warning(  # LE-4
        analysis_inputs["dwi"], will_run_targets, config.select_streamlines, layout.outputs, config=config)
    if disk_warning:
        plan_warnings.append(disk_warning)
    if "parcellation" in will_run_targets:
        _parcel_mem_level, parcel_mem_warning = _ddparcel_host_memory_preflight()
        if parcel_mem_warning:
            plan_warnings.append(parcel_mem_warning)
    plan = RunPlanResult(
        subject_id=config.subject_id,
        subject_root=subject_root,
        output_root=layout.outputs,
        run_name=run_name,
        targets=targets,
        run_plan_path=_run_plan_path(layout, run_name),
        items=tuple(items),
        warnings=tuple(plan_warnings),
    )
    if write:
        _write_run_plan(plan)
    return plan


def _safe_task_dir_name(name: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in name).strip("_") or "task"


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_ARCHIVE_METADATA_SNAPSHOT_MAX_BYTES = 16 * 1024 * 1024


def _snapshot_archived_manifest(
    payload: dict[str, Any],
    *,
    history_dir: Path,
    run_name: str,
    revision: str,
) -> dict[str, Any]:
    """Attach artifact fingerprints and snapshot small JSON QC/manifest files for an archived run.

    Avoids duplicating large binary outputs (``.nii.gz``/``.trk``/``.vtk``/``.tck``) while
    making archived QC/stage-manifest records immutable and detecting
    when live outputs on disk have been superseded by a newer run.
    """
    from shared.qc_utils import (
        _lookup_artifact_fingerprint,
        artifact_fingerprint_matches,
        build_manifest_artifact_fingerprints,
        compute_artifact_fingerprint,
    )

    archived_payload = json.loads(json.dumps(payload))
    run_id = str(archived_payload.get("run_id") or f"{run_name}:{revision}")
    archived_payload["run_id"] = run_id
    archived_payload["archived"] = True
    archived_payload["archive_revision"] = revision

    existing_out_fps = (
        dict(archived_payload.get("output_fingerprints"))
        if isinstance(archived_payload.get("output_fingerprints"), dict)
        else {}
    )
    existing_qc_fps = (
        dict(archived_payload.get("qc_fingerprints"))
        if isinstance(archived_payload.get("qc_fingerprints"), dict)
        else {}
    )
    fresh_out_fps, fresh_qc_fps = build_manifest_artifact_fingerprints(archived_payload, run_id=run_id)
    for key, fp in fresh_out_fps.items():
        existing_out_fps.setdefault(key, fp)
    for key, fp in fresh_qc_fps.items():
        existing_qc_fps.setdefault(key, fp)

    snapshots_dir = history_dir / "snapshots"
    copied_by_source: dict[str, Path] = {}

    def _snapshot_small_json(raw_path: Any, label: str) -> Optional[Path]:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        src = Path(raw_path).expanduser()
        if not src.is_absolute() or not src.is_file():
            return None
        try:
            resolved_src = src.resolve()
            if resolved_src.stat().st_size > _ARCHIVE_METADATA_SNAPSHOT_MAX_BYTES:
                return None
        except OSError:
            return None
        src_key = resolved_src.as_posix()
        # Never snapshot a live QC/manifest file that was already overwritten before archiving.
        recorded_fp = _lookup_artifact_fingerprint(existing_qc_fps, resolved_src)
        if recorded_fp is not None and not artifact_fingerprint_matches(recorded_fp, resolved_src):
            return None
        cached_snap = copied_by_source.get(src_key)
        if cached_snap is not None:
            return cached_snap
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        safe_name = _safe_task_dir_name(src.stem) + (src.suffix or ".json")
        dest = snapshots_dir / f"{label}_{safe_name}"
        shutil.copy2(resolved_src, dest)
        copied_by_source[src_key] = dest
        try:
            snap_key = dest.resolve().as_posix()
            existing_qc_fps[snap_key] = compute_artifact_fingerprint(dest, run_id=run_id)
        except OSError:
            pass
        return dest

    tasks = archived_payload.get("tasks")
    if isinstance(tasks, list):
        for idx, task in enumerate(tasks):
            if not isinstance(task, dict):
                continue
            orig_qc = task.get("qc_path")
            qc_snap = _snapshot_small_json(orig_qc, f"t{idx:03d}_qc")
            if qc_snap is not None:
                task.setdefault("original_qc_path", orig_qc)
                task["qc_path"] = qc_snap.as_posix()
            orig_man = task.get("manifest_path")
            man_snap = _snapshot_small_json(orig_man, f"t{idx:03d}_manifest")
            if man_snap is not None:
                task.setdefault("original_manifest_path", orig_man)
                task["manifest_path"] = man_snap.as_posix()
            outputs = task.get("outputs")
            if isinstance(outputs, dict):
                for key in ("qc", "qc_path"):
                    val = outputs.get(key)
                    if isinstance(val, str) and val.strip():
                        snap = qc_snap if val == orig_qc and qc_snap is not None else _snapshot_small_json(val, f"t{idx:03d}_{key}")
                        if snap is not None:
                            outputs[key] = snap.as_posix()
                for key in ("manifest", "manifest_path"):
                    val = outputs.get(key)
                    if isinstance(val, str) and val.strip():
                        snap = man_snap if val == orig_man and man_snap is not None else _snapshot_small_json(val, f"t{idx:03d}_{key}")
                        if snap is not None:
                            outputs[key] = snap.as_posix()

    archived_payload["output_fingerprints"] = existing_out_fps
    archived_payload["qc_fingerprints"] = existing_qc_fps
    return archived_payload


def _archive_existing_run_records(layout, run_name: str) -> dict[str, Path]:
    """Preserve prior run-level provenance before reusing a run name."""

    sources = {
        "orchestration_manifest": layout.run_metadata / f"{run_name}_orchestration_manifest.json",
        "run_plan": _run_plan_path(layout, run_name),
    }
    existing = {key: path for key, path in sources.items() if path.is_file()}
    if not existing:
        return {}

    revision = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    history_dir = layout.run_metadata / "history" / run_name / revision
    history_dir.mkdir(parents=True, exist_ok=False)
    archived: dict[str, Path] = {}
    for key, source in existing.items():
        destination = history_dir / source.name
        if key == "orchestration_manifest":
            try:
                payload = json.loads(source.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = None
            if isinstance(payload, dict):
                enriched = _snapshot_archived_manifest(
                    payload,
                    history_dir=history_dir,
                    run_name=run_name,
                    revision=revision,
                )
                destination.write_text(json.dumps(enriched, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                archived[key] = destination
                continue
        shutil.copy2(source, destination)
        archived[key] = destination
    return archived


def _archive_previous_attempt(layout, run_name: str) -> dict[str, Path]:
    attempt = _ORCHESTRATION_ATTEMPT.get()
    if attempt is None:
        return _archive_existing_run_records(layout, run_name)
    key = layout.run_metadata / run_name
    if key not in attempt.archived_records:
        attempt.archived_records[key] = _archive_existing_run_records(layout, run_name)
    return attempt.archived_records[key]


class _TimedTaskList(list):
    def __init__(
        self,
        start_monotonic: float,
        on_append: Optional[Callable[[list[ProductTaskRecord]], None]] = None,
    ) -> None:
        super().__init__()
        self._last_monotonic = start_monotonic
        self._last_wall = datetime.now(timezone.utc)
        self._on_append = on_append

    def append(self, task: ProductTaskRecord) -> None:  # type: ignore[override]
        _CURRENT_STAGE.set("")  # LE-6: a recorded task ends the running stage; a later error is not blamed on it
        now = time.monotonic()
        now_wall = datetime.now(timezone.utc)
        runtime = max(0.0, now - self._last_monotonic)
        ended_at = now_wall.isoformat(timespec="seconds")
        started_at = task.started_at or self._last_wall.isoformat(timespec="seconds")
        timed_task = replace(
            task,
            started_at=started_at,
            ended_at=task.ended_at or ended_at,
            runtime_seconds=task.runtime_seconds if task.runtime_seconds is not None else runtime,
            logs=task.logs
            or (
                f"{task.name} {task.status}" + (f": {task.reason}" if task.reason else ""),
            ),
        )
        super().append(timed_task)
        self._last_monotonic = now
        self._last_wall = now_wall
        if self._on_append is not None:
            self._on_append(self)


def _task_provenance(plan: RunPlanResult, task_name: str) -> dict[str, object]:
    """C3: ``requested`` / ``required_by`` for a manifest task entry."""

    item = next((item for item in plan.items if item.task_name == task_name), None)
    return {"requested": item.requested if item else True, "required_by": list(item.required_by) if item else []}


def _write_orchestration_checkpoint(
    *,
    path: Path,
    config: ProductOrchestratorConfig,
    plan: RunPlanResult,
    targets: tuple[str, ...],
    tasks: list[ProductTaskRecord],
    previous_run_records: dict[str, Path],
) -> None:
    attempt = _ORCHESTRATION_ATTEMPT.get()
    payload = {
        "kind": "slicerddsurfer_product_orchestration",
        "version": 1,
        "status": "running",
        "subject_id": config.subject_id,
        "subject_root": config.subject_root.expanduser().resolve().as_posix(),
        "output_root": plan.output_root.as_posix(),
        "run_name": plan.run_name,
        **({"run_id": attempt.run_id} if attempt is not None else {}),
        "targets": list(targets),
        "execute": bool(config.execute),
        "run_plan_path": plan.run_plan_path.as_posix(),
        "bundle_tractography_backend": config.bundle_tractography_backend,
        "bundle_sources": _recorded_bundle_sources(config),
        "preflight_blocked_by_backend": config.preflight_blocked_by_backend,
        "previous_run_records": {key: value.as_posix() for key, value in previous_run_records.items()},
        "updated_at": _now_utc(),
        "tasks": [
            {
                "name": task.name,
                "status": task.status,
                "reason": task.reason,
                "manifest_path": task.manifest_path.as_posix() if task.manifest_path else None,
                "qc_path": task.qc_path.as_posix() if task.qc_path else None,
                "outputs": task.outputs,
                "started_at": task.started_at,
                "ended_at": task.ended_at,
                "runtime_seconds": task.runtime_seconds,
                **_task_provenance(plan, task.name),
                **({"regional_statistics": task.regional_statistics} if task.regional_statistics else {}),
            }
            for task in tasks
        ],
        "closure": {"required_by": {key: list(value) for key, value in config.target_required_by.items()}},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _mark_orchestration_failed(config: ProductOrchestratorConfig, error: BaseException, stage: str = "") -> Path:
    raw_subject = config.subject_root.expanduser()
    subject_root = (raw_subject.parent if raw_subject.is_file() else raw_subject).resolve()
    output_root = config.output_root.expanduser().resolve() if config.output_root is not None else None
    layout = subject_layout(subject_root, output_root=output_root)
    run_name = normalize_run_name(config.run_name)
    path = layout.run_metadata / f"{run_name}_orchestration_manifest.json"
    attempt = _ORCHESTRATION_ATTEMPT.get() or _new_orchestration_attempt(run_name)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = None
    if not isinstance(payload, dict) or payload.get("run_id") != attempt.run_id:
        previous_run_records = _archive_previous_attempt(layout, run_name)
        payload = {
            "kind": "slicerddsurfer_product_orchestration",
            "version": 1,
            "subject_id": config.subject_id,
            "subject_root": subject_root.as_posix(),
            "output_root": layout.outputs.as_posix(),
            "run_name": run_name,
            "run_id": attempt.run_id,
            "targets": list(config.targets),
            "execute": bool(config.execute),
            "tasks": [],
            "previous_run_records": {key: value.as_posix() for key, value in previous_run_records.items()},
        }
    payload.update(
        {
            "status": "failed",
            "ended_at": _now_utc(),
            "failure": {
                "type": type(error).__name__,
                "message": stage_failure_text(stage, error, output_root) if stage else str(error),  # LE-6
                **({"stage": stage, "error": str(error)} if stage else {}),
            },
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    if config.execute and config.write_run_record:
        _write_run_record_best_effort(path, None)  # a failed run is also archived
    return path


def _mark_orchestration_failed_under_lock(
    config: ProductOrchestratorConfig,
    error: BaseException,
    stage: str = "",
) -> Optional[Path]:
    """Record failed orchestration status strictly while holding the workspace lock.

    If another active run holds the workspace lock, refuse to overwrite its live
    manifest and return ``None``.
    """
    from shared.workspace_lock import WorkspaceLockError, subject_workspace_lock

    raw_subject = config.subject_root.expanduser()
    lock_base = raw_subject.parent if raw_subject.is_file() else raw_subject
    output_root = config.output_root.expanduser().resolve() if config.output_root is not None else None
    layout = subject_layout(lock_base.resolve(), output_root=output_root)
    run_name = normalize_run_name(config.run_name)
    try:
        with subject_workspace_lock(layout, subject_id=config.subject_id, run_name=run_name):
            return _mark_orchestration_failed(config, error, stage)
    except WorkspaceLockError:
        return None


def _write_run_record_best_effort(manifest_path: Path, log) -> None:
    """Write run_record.json beside the manifest; a record error must never fail or hide a run."""
    try:
        from shared.run_record import write_run_record

        write_run_record(manifest_path)
    except Exception as exc:  # pragma: no cover - archiving must not break pipeline execution
        _emit(f"[RunRecord] run_record.json was not written: {exc}", log)


def _write_normalized_task_records(
    *,
    layout,
    run_name: str,
    config: ProductOrchestratorConfig,
    tasks: list[ProductTaskRecord],
    plan: RunPlanResult,
    orchestration_manifest_path: Path,
) -> dict[str, dict[str, str]]:
    """Write one stable manifest/qc/logs directory per task.

    Product-specific pipelines keep their native manifest/QC paths. This layer
    gives the Slicer UI, CLI, and regression scripts one schema to inspect.
    """

    task_root = layout.run_metadata / "tasks" / run_name
    task_root.mkdir(parents=True, exist_ok=True)
    plan_by_task = {item.task_name: item for item in plan.items}
    normalized: dict[str, dict[str, str]] = {}
    for task in tasks:
        task_dir = task_root / _safe_task_dir_name(task.name)
        logs_dir = task_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        plan_item = plan_by_task.get(task.name)
        reused = task.status == "skipped" or bool(plan_item.reused if plan_item else False)
        normalized_manifest_path = task_dir / "manifest.json"
        normalized_qc_path = task_dir / "qc.json"
        log_path = logs_dir / "task.log"
        record = {
            "kind": "slicerddsurfer_task_manifest",
            "version": 1,
            "schema": "slicerddsurfer.task.v1",
            "subject_id": config.subject_id,
            "subject_root": config.subject_root.expanduser().resolve().as_posix(),
            "output_root": layout.outputs.as_posix(),
            "run_name": run_name,
            "target": plan_item.target if plan_item else task.name.split(".", 1)[0],
            "task_name": task.name,
            "status": task.status,
            "reason": task.reason,
            "reason_category": plan_item.reason_category if plan_item else "",
            "requested": plan_item.requested if plan_item else True,
            "required_by": list(plan_item.required_by) if plan_item else [],
            "reused": reused,
            "started_at": task.started_at,
            "ended_at": task.ended_at,
            "runtime_seconds": task.runtime_seconds,
            **({"regional_statistics": task.regional_statistics} if task.regional_statistics else {}),
            "created_at": _now_utc(),
            "inputs": plan_item.inputs if plan_item else {},
            "outputs": task.outputs or (plan_item.outputs if plan_item else {}),
            "dependencies": plan_item.dependencies if plan_item else {},
            "native_manifest_path": task.manifest_path.as_posix() if task.manifest_path else None,
            "native_qc_path": task.qc_path.as_posix() if task.qc_path else None,
            "orchestration_manifest_path": orchestration_manifest_path.as_posix(),
            "run_plan_path": plan.run_plan_path.as_posix(),
            "qc_path": normalized_qc_path.as_posix(),
            "logs_dir": logs_dir.as_posix(),
        }
        qc = {
            "kind": "slicerddsurfer_task_qc",
            "version": 1,
            "schema": "slicerddsurfer.task_qc.v1",
            "subject_id": config.subject_id,
            "run_name": run_name,
            "task_name": task.name,
            "status": task.status,
            "reason": task.reason,
            "reason_category": plan_item.reason_category if plan_item else "",
            "reused": reused,
            "started_at": task.started_at,
            "ended_at": task.ended_at,
            "runtime_seconds": task.runtime_seconds,
            "checks": {
                "normalized_manifest_written": True,
                "native_manifest_exists": bool(task.manifest_path and task.manifest_path.is_file()),
                "native_qc_exists": bool(task.qc_path and task.qc_path.is_file()),
                "declared_output_count": len(task.outputs),
            },
            "created_at": record["created_at"],
        }
        normalized_manifest_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        normalized_qc_path.write_text(json.dumps(qc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        log_path.write_text(
            f"{record['created_at']} {task.name} {task.status}"
            + (f" ({task.reason})" if task.reason else "")
            + "\n"
            + "\n".join(task.logs)
            + ("\n" if task.logs else ""),
            encoding="utf-8",
        )
        normalized[task.name] = {
            "manifest_path": normalized_manifest_path.as_posix(),
            "qc_path": normalized_qc_path.as_posix(),
            "logs_dir": logs_dir.as_posix(),
        }
    return normalized


def _expected_output_top_dirs(targets: tuple[str, ...]) -> set[str]:
    expected = {"00_run_metadata", "06_qc"}
    selected = set(targets)
    if selected & {"segmentation", "parcellation", "surface", "surface_postprocess"}:
        expected.add(ANATOMY_OUTPUT_NAME)
    if selected & {"microstructure", "microstructure_freewater", "microstructure_noddi", "microstructure_dki", "microstructure_ifw"}:
        expected.add("02_microstructure")
    if selected & {"tractography", "saf"}:
        expected.add("03_tractography")
    if selected & {"bundles", "wma", "tractcloud"}:
        expected.add("04_bundles")
    if "connectome" in selected:
        expected.add("05_connectome")
    return expected


def _audit_output_tree(layout, *, subject_id: str, selected_targets: tuple[str, ...] = ()) -> dict[str, object]:
    expected_top_dirs = _expected_output_top_dirs(selected_targets)
    optional_missing = {"06_qc"}
    warnings: list[str] = []
    outputs = layout.outputs
    present_top_dirs = sorted(path.name for path in outputs.iterdir() if path.is_dir()) if outputs.is_dir() else []
    missing = sorted(name for name in expected_top_dirs - optional_missing if not (
        (outputs / name).exists() or
        (name == ANATOMY_OUTPUT_NAME and any((outputs / leg).is_dir() for leg in (LEGACY_ANATOMY_OUTPUT_NAME, "03_structural")))
    ))
    for name in missing:
        warnings.append(f"missing canonical output directory: {name}")
    nested_outputs = outputs / subject_id / "outputs"
    if nested_outputs.exists():
        warnings.append(f"unexpected nested subject outputs: {nested_outputs.as_posix()}")
    legacy_names = {
        "microstructure",
        "ddseg",
        "ddparcel",
        "ddsurfer",
        "tractography",
        "connectome",
        "validation",
        "01_preproc",
        "03_anatomy",
        "03_structural",
        "04_tractography",
        "05_statistics",
        "06_slicer_scene_report",
    }
    legacy_present = sorted(name for name in legacy_names if (outputs / name).exists())
    for name in legacy_present:
        warnings.append(f"legacy top-level output should be moved under canonical tree or cache: {name}")
    audit = {
        "kind": "slicerddsurfer_output_tree_audit",
        "version": 1,
        "schema": "slicerddsurfer.output_tree_audit.v1",
        "subject_id": subject_id,
        "output_root": outputs.as_posix(),
        "present_top_dirs": present_top_dirs,
        "expected_top_dirs": sorted(expected_top_dirs),
        "warnings": warnings,
        "status": "warning" if warnings else "passed",
        "created_at": _now_utc(),
    }
    audit_path = layout.run_metadata / "output_tree_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    audit["path"] = audit_path.as_posix()
    return audit


def _write_output_tree_semantics(
    *,
    layout,
    subject_id: str,
    requested_targets: tuple[str, ...],
    run_targets: tuple[str, ...],
    tasks: list[ProductTaskRecord],
) -> dict[str, object]:
    """Write user-facing reasons for canonical output directory state."""

    task_status_by_target = {
        task.name.split(".", 1)[0]: {
            "task_name": task.name,
            "status": task.status,
            "reason": task.reason,
        }
        for task in tasks
    }
    requested = set(requested_targets)
    runnable = set(run_targets)
    entries: list[dict[str, Any]] = []
    directory_targets: list[tuple[str, tuple[str, ...], str]] = [
        ("00_run_metadata", ("validation",), "Run metadata, validation, environment and orchestration manifests."),
        (ANATOMY_OUTPUT_NAME, ("segmentation", "parcellation", "surface", "surface_postprocess"), "Tissue segmentation, brain parcellation, cortical surfaces and morphometry."),
        ("02_microstructure", ("microstructure", "microstructure_freewater", "microstructure_noddi", "microstructure_dki", "microstructure_ifw"), "Microstructure scalar maps and regional ROI summaries."),
        ("03_tractography", ("tractography", "saf"), "Whole-brain and short-association tractography deliverables."),
        ("04_bundles", ("bundles", "wma", "tractcloud"), "Extracted and clustered white-matter bundle deliverables."),
        ("05_connectome", ("connectome",), "Structural connectome matrices, nodes and parcellation tables."),
        ("06_qc", tuple(TARGET_ORDER), "Concise per-algorithm plain-text QC summaries."),
    ]
    if (layout.outputs / LEGACY_ANATOMY_OUTPUT_NAME).is_dir():
        directory_targets.append((LEGACY_ANATOMY_OUTPUT_NAME,
                                  ("segmentation", "parcellation", "surface", "surface_postprocess"),
                                  "Historical anatomy outputs retained in place for compatible reading."))
    for relative, targets, description in directory_targets:
        path = layout.outputs / relative
        selected_here = bool(requested & set(targets)) or relative == "00_run_metadata"
        runnable_here = bool(runnable & set(targets)) or relative == "00_run_metadata"
        file_count, size_bytes = _path_stats(path)
        if not selected_here:
            state = "not_selected_existing" if path.exists() else "not_selected_absent"
        elif not runnable_here:
            state = "blocked_existing" if path.exists() else "blocked_absent"
        elif path.exists() and file_count:
            state = "selected_has_outputs"
        elif path.exists():
            state = "selected_empty"
        else:
            state = "selected_not_created_yet"
        related_tasks = [
            task_status_by_target[target]
            for target in targets
            if target in task_status_by_target
        ]
        entries.append(
            {
                "path": relative,
                "absolute_path": path.as_posix(),
                "state": state,
                "selected": selected_here,
                "runnable": runnable_here,
                "exists": path.exists(),
                "file_count": file_count,
                "size_bytes": size_bytes,
                "related_targets": list(targets),
                "related_tasks": related_tasks,
                "description": description,
            }
        )
    payload = {
        "kind": "slicerddsurfer_output_tree_semantics",
        "version": 1,
        "schema": "slicerddsurfer.output_tree_semantics.v1",
        "subject_id": subject_id,
        "output_root": layout.outputs.as_posix(),
        "requested_targets": list(requested_targets),
        "run_targets": list(run_targets),
        "entries": entries,
        "created_at": _now_utc(),
    }
    path = layout.run_metadata / "output_tree_semantics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    payload["path"] = path.as_posix()
    return payload


def _path_stats(path: Path) -> tuple[int, int]:
    """Return (file_count, size_bytes) for an existing file or directory."""

    if not path.exists():
        return 0, 0
    if path.is_file():
        try:
            return 1, path.stat().st_size
        except OSError:
            return 1, 0
    if not path.is_dir():
        return 0, 0
    file_count = 0
    size_bytes = 0
    for child in path.rglob("*"):
        if not child.is_file():
            continue
        file_count += 1
        try:
            size_bytes += child.stat().st_size
        except OSError:
            pass
    return file_count, size_bytes


def _path_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _declared_task_output_stats(task: ProductTaskRecord, *, scan_records=None) -> tuple[int, int]:
    candidates: list[Path] = []
    for value in (task.outputs or {}).values():
        if not value:
            continue
        path = Path(str(value)).expanduser()
        if not path.exists():
            continue
        try:
            normalized_path = path.resolve()
        except OSError:
            normalized_path = path
        candidates.append(normalized_path)

    roots: list[Path] = []
    for path in candidates:
        if any(path == existing or _path_within(path, existing) for existing in roots):
            continue
        if path.is_dir():
            roots = [existing for existing in roots if not _path_within(existing, path)]
        roots.append(path)

    total_files = 0
    total_bytes = 0
    for path in roots:
        started = time.monotonic()
        file_count, size_bytes = _path_stats(path)
        if scan_records is not None:
            scan_records.append(dict(path=path.as_posix(), file_count=file_count, size_bytes=size_bytes,
                                     seconds=time.monotonic() - started))
        total_files += file_count
        total_bytes += size_bytes
    return total_files, total_bytes


def _top_dir_stats(output_root: Path) -> list[dict[str, object]]:
    stats: dict[str, dict[str, object]] = {}
    if not output_root.is_dir():
        return []
    for path in output_root.rglob("*"):
        if not path.is_file():
            continue
        try:
            top_name = path.relative_to(output_root).parts[0]
        except (IndexError, ValueError):
            continue
        row = stats.setdefault(top_name, {"path": top_name, "file_count": 0, "size_bytes": 0})
        row["file_count"] = int(row["file_count"]) + 1
        try:
            row["size_bytes"] = int(row["size_bytes"]) + path.stat().st_size
        except OSError:
            pass
    return [stats[name] for name in sorted(stats)]


def _build_performance_profile(
    *,
    layout,
    run_name: str,
    tasks: list[ProductTaskRecord],
    orchestration_elapsed_seconds: float,
) -> dict[str, object]:
    task_rows = []
    scan_records = []
    for task in tasks:
        output_files, output_bytes = _declared_task_output_stats(task, scan_records=scan_records)
        task_rows.append(
            {
                "name": task.name,
                "status": task.status,
                "runtime_seconds": float(task.runtime_seconds or 0.0),
                "declared_output_files": output_files,
                "declared_output_bytes": output_bytes,
                "reason": task.reason,
                "started_at": task.started_at,
                "ended_at": task.ended_at,
                "wall_time_fraction": (float(task.runtime_seconds or 0.0) / orchestration_elapsed_seconds
                                       if orchestration_elapsed_seconds > 0 else None),
            }
        )

    output_root = layout.outputs
    top_scan_started = time.monotonic()
    top_dirs = _top_dir_stats(output_root)
    top_scan_seconds = time.monotonic() - top_scan_started

    profile = {
        "kind": "slicerddsurfer_performance_profile",
        "version": 1,
        "schema": "slicerddsurfer.performance_profile.v1",
        "run_name": run_name,
        "output_root": output_root.as_posix(),
        "created_at": _now_utc(),
        "orchestration_elapsed_seconds": orchestration_elapsed_seconds,
        "task_runtime_seconds_total": sum(float(row["runtime_seconds"]) for row in task_rows),
        "task_intervals": task_rows,
        "directory_statistics": dict(declared_output_queries=scan_records, top_level_scan_seconds=top_scan_seconds,
                                     total_scan_seconds=top_scan_seconds + sum(row['seconds'] for row in scan_records)),
        "profile_notes": [
            "Task runtime_seconds use explicit subprocess intervals when available; otherwise they measure elapsed time between orchestrator task appends.",
            "Skipped task runtimes measure resume detection overhead, not the original compute runtime.",
            "Declared output sizes are computed from task output paths that exist when the manifest is written.",
            "Concurrent task intervals overlap: summed task seconds/fractions are not workflow wall time or speedup. Compare fresh matched complete runs, not sums of historical tasks.",
        ],
        "slowest_tasks": sorted(task_rows, key=lambda row: float(row["runtime_seconds"]), reverse=True)[:8],
        "largest_task_outputs": sorted(task_rows, key=lambda row: int(row["declared_output_bytes"]), reverse=True)[:8],
        "largest_top_dirs": sorted(top_dirs, key=lambda row: int(row["size_bytes"]), reverse=True)[:8],
        "top_dirs": top_dirs,
    }
    profile_path = layout.run_metadata / f"{run_name}_performance_profile.json"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile["path"] = profile_path.as_posix()
    profile_path.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return profile


def _parallel_model_products(config, targets, parcellation, log):
    _emit('[Orchestrator] Running independent microstructure model processes',log)
    from microstructure import MicrostructureConfig, run_microstructure
    from shared.pipeline import find_subject_root, resolve_preprocessed_input_bundle, ensure_native_dti_bundle
    from shared.brain_mask import brain_mask_config_from_options

    raw = find_subject_root(config.subject_root, config.subject_id,
        brain_mask_config=brain_mask_config_from_options(config),
        output_root=config.output_root)
    raw = resolve_preprocessed_input_bundle(raw, output_root=config.output_root)
    native = ensure_native_dti_bundle(raw, fit_method=config.microstructure_fit_method, reuse=True, log=log)
    layout = subject_layout(config.subject_root, output_root=config.output_root)
    micro_stage_dir = layout.stage_cache("02_microstructure")
    stage_device = _stage_compute_device(config)
    result = run_microstructure(MicrostructureConfig(config.subject_id,raw,native,micro_stage_dir,
        roi_label_map=parcellation,run_free_water='microstructure_freewater' in targets,
        run_noddi='microstructure_noddi' in targets,run_dki='microstructure_dki' in targets,
        dki_fit_method=config.microstructure_dki_fit_method,
        dki_matlab_executable=config.microstructure_dki_matlab_executable,
        dki_mkcurve_root=config.microstructure_dki_mkcurve_root,
        dki_execution={"device": stage_device, **dict(config.microstructure_dki_execution or {})},
        free_water_chunk_size=config.microstructure_free_water_chunk_size,
        free_water_engine=config.microstructure_free_water_engine,
        free_water_n_jobs=config.microstructure_free_water_n_jobs,
        free_water_vox_per_chunk=config.microstructure_free_water_vox_per_chunk,
        free_water_max_fraction_for_tissue=config.microstructure_free_water_max_fraction_for_tissue,
        free_water_device=stage_device,
        noddi_device=stage_device,
        force_recompute=not config.resume,max_parallel_models=config.max_parallel_models),log=log)
    if getattr(result, "roi_stats_csv_path", None) is not None:
        _publish_optional(result.roi_stats_csv_path, layout.microstructure / f"{config.subject_id}_ROIWise-Microstructure.csv")
    schedule = getattr(result, "compute_schedule", None)
    if isinstance(schedule, dict) and isinstance(schedule.get("jobs"), list):
        rows = {row["name"]: row for row in schedule["jobs"]}
        fallback_reason = None
    else:
        rows = {
            target.removeprefix("microstructure_"): {}
            for target in targets
            if target.startswith("microstructure_")
        }
        fallback_reason = "Sequential fallback (resource budget insufficient for parallel models)"
    getters = {'freewater':_microstructure_freewater_outputs,'noddi':_microstructure_noddi_outputs}
    publishers = {
        'freewater': _publish_microstructure_freewater_outputs,
        'noddi': _publish_microstructure_noddi_outputs,
        'dki': _publish_microstructure_dki_outputs,
    }
    tasks = {}
    for stage,row in rows.items():
        if stage == 'dki':
            product = result.dki_result
            if product is None:
                continue
            raw_outputs = dict(product.outputs)
            raw_outputs.update({f'mkcurve_{key}':value for key,value in product.mkcurve_outputs.items()})
            manifest,qc = product.manifest_path,product.qc_path
        else:
            raw_outputs = getters[stage](config.subject_root,config.subject_id,config.output_root)
            manifest,qc = raw_outputs['manifest'],raw_outputs['qc']
        published_outputs = publishers[stage](raw_outputs, layout, config.subject_id)
        tasks['microstructure_'+stage] = ProductTaskRecord(name='microstructure.'+stage,status='completed',
            reason=fallback_reason or 'Independent process; shared ROI statistics published after all model fits',
            manifest_path=manifest,qc_path=qc,outputs=published_outputs,
            started_at=row.get('started_at'),ended_at=row.get('ended_at'),runtime_seconds=row.get('runtime_seconds'),
            logs=(row['log'],) if row.get('log') else ())
    return tasks


def _run_subject_products_impl(
    config: ProductOrchestratorConfig,
    *,
    log: Optional[Callable[[str], None]] = None,
) -> ProductOrchestratorResult:
    """Run or plan selected products from a shared subject root."""

    config = _with_preprocessing_pe_decision(_with_shared_bundle_resources(_with_closure(config)))
    if not config.subject_id.strip():
        raise ValueError("subject_id is required.")
    if config.select_streamlines <= 0:
        raise ValueError("select_streamlines must be > 0.")
    if config.max_parallel_models not in (1, 2, 3):
        raise ValueError('max_parallel_models must be 1, 2 or 3')
    if config.dti_min_length_mm < 0 or config.dti_max_length_mm <= config.dti_min_length_mm:
        raise ValueError("DTI streamline lengths require 0 <= dti_min_length_mm < dti_max_length_mm.")
    if config.mrtrix_nthreads is not None and config.mrtrix_nthreads < 0:
        raise ValueError("mrtrix_nthreads must be >= 0 when set.")
    _validate_tractography_settings(config)
    _validate_surface_settings(config)
    if config.microstructure_free_water_chunk_size <= 0:
        raise ValueError("microstructure_free_water_chunk_size must be > 0.")
    if config.microstructure_free_water_engine not in {"serial", "joblib", "dask", "ray"}:
        raise ValueError("microstructure_free_water_engine must be one of: serial, joblib, dask, ray.")
    if config.microstructure_free_water_vox_per_chunk is not None and config.microstructure_free_water_vox_per_chunk <= 0:
        raise ValueError("microstructure_free_water_vox_per_chunk must be > 0.")
    if not 0.0 < float(config.microstructure_free_water_max_fraction_for_tissue) < 1.0:
        raise ValueError("microstructure_free_water_max_fraction_for_tissue must be between 0 and 1.")
    if config.tractography_backend not in TRACTOGRAPHY_BACKENDS:
        raise ValueError("tractography_backend must be one of: csd_act, ukf, dti_det, saf.")
    bundle_backends = _normalize_bundle_backends(config.bundle_backend)
    if config.connectome_backend not in {"auto", "python", "mrtrix"}:
        raise ValueError("connectome_backend must be one of: auto, python, mrtrix.")

    targets = _normalize_targets(config)
    from shared.pipeline import resolve_subject_root_dir
    subject_root = resolve_subject_root_dir(config.subject_root, config.subject_id).expanduser().resolve()
    if subject_root != config.subject_root:
        config = replace(config, subject_root=subject_root)
    if subject_root.is_file():
        subject_root = subject_root.parent  # planning still inspects the exact file in config
    output_root = config.output_root.expanduser().resolve() if config.output_root is not None else None
    layout = subject_layout(subject_root, output_root=output_root)
    run_name = normalize_run_name(config.run_name)
    from shared.workspace_lock import WorkspaceLockError, subject_workspace_lock

    with subject_workspace_lock(layout, subject_id=config.subject_id, run_name=run_name):
        try:
            return _run_subject_products_locked(
                config=config,
                targets=targets,
                subject_root=subject_root,
                output_root=output_root,
                layout=layout,
                run_name=run_name,
                bundle_backends=bundle_backends,
                log=log,
            )
        except WorkspaceLockError:
            raise
        except Exception as exc:
            if _FAILURE_RECORDED_EXC.get() is not exc:
                stage = _CURRENT_STAGE.get()
                _mark_orchestration_failed(config, exc, stage)
                _FAILURE_RECORDED_EXC.set(exc)
            raise


def _run_subject_products_locked(
    *,
    config: ProductOrchestratorConfig,
    targets: tuple[str, ...],
    subject_root: Path,
    output_root: Optional[Path],
    layout,
    run_name: str,
    bundle_backends: tuple[str, ...],
    log: Optional[Callable[[str], None]] = None,
) -> ProductOrchestratorResult:
    primary_tractography_backend = _primary_tractography_backend(config)
    start = time.monotonic()
    previous_run_records = _archive_previous_attempt(layout, run_name)
    plan = plan_subject_products(config, write=True)
    planning_seconds = time.monotonic() - start
    for plan_warning in plan.warnings:
        _emit("[Orchestrator] WARNING: " + plan_warning, log)  # LE-4
    manifest_path = layout.run_metadata / f"{run_name}_orchestration_manifest.json"
    tasks: list[ProductTaskRecord] = _TimedTaskList(
        start,
        on_append=lambda current: _write_orchestration_checkpoint(
            path=manifest_path,
            config=config,
            plan=plan,
            targets=targets,
            tasks=current,
            previous_run_records=previous_run_records,
        ),
    )
    _write_orchestration_checkpoint(
        path=manifest_path,
        config=config,
        plan=plan,
        targets=targets,
        tasks=tasks,
        previous_run_records=previous_run_records,
    )
    plan_by_target = {item.target: item for item in plan.items}
    preflight_blocked_targets = {
        target: reason
        for target, reason in (config.preflight_blocked_targets or {}).items()
        if target in targets and reason and plan_by_target.get(target) is not None and plan_by_target[target].status == "blocked"
    }
    run_targets = tuple(target for target in targets if target not in preflight_blocked_targets)

    input_started = time.monotonic()
    materialize_canonical_output_tree(subject_root, output_root=output_root, mode="symlink", archive_legacy=False)
    from shared.brain_mask import brain_mask_config_from_options
    had_user_mask = _has_user_supplied_mask(subject_root)
    selected_mask_config = brain_mask_config_from_options(config)
    if _resolved_preprocessing_stages(config) is not None and not had_user_mask and selected_mask_config.backend == "provided":
        selected_mask_config = replace(selected_mask_config, backend="pnl_cnn")
    initial_raw = _resolve_raw_inputs(subject_root, output_root)
    mask_failure = ""
    preproc_mask = layout.preproc / "nodif_brain_mask.nii.gz"
    needs_mask_resolve = (not had_user_mask) and (
        not initial_raw["mask"].is_file() or not preproc_mask.is_file()
    )
    if (
        config.execute
        and needs_mask_resolve
        and all(initial_raw[key].is_file() for key in ("dwi", "bval", "bvec"))
    ):
        from shared.pipeline import find_subject_root

        try:
            find_subject_root(
                subject_root,
                config.subject_id,
                brain_mask_config=selected_mask_config,
                output_root=output_root,
            )
        except (FileNotFoundError, RuntimeError) as exc:
            mask_failure = mask_failure_message(str(exc))
            _emit(f"[Brain mask] {mask_failure}", log)
    raw = _resolve_raw_inputs(subject_root, output_root)

    for target in targets:
        if target in preflight_blocked_targets:
            tasks.append(
                ProductTaskRecord(
                    name=_task_name_for_target(target, config),
                    status="blocked",
                    reason=preflight_blocked_targets[target],
                )
            )

    dwi_targets = _dwi_targets(config)
    input_validation_path = None
    input_blocked_targets = {}
    from shared.convertible_input import find_convertible_input
    from shared.dicom_input import is_dicom_root
    if not config.execute and "validation" in run_targets and (
            find_convertible_input(config.subject_root) is not None or is_dicom_root(config.subject_root)):
        tasks.append(ProductTaskRecord(name="validation", status="planned",
                                       reason="Validate the normalized DWI and gradients after import."))
    elif "validation" in run_targets or (config.execute and dwi_targets.intersection(run_targets)):
        validation = validate_subject_inputs(
            InputValidationConfig(
                subject_id=config.subject_id,
                input_root=subject_root,
                output_dir=layout.run_metadata / "validation",
                dependency_groups=("core",),
                brain_mask_backend=selected_mask_config.backend,
                brain_mask_device=config.brain_mask_device,
                pnl_mask_python=config.pnl_mask_python,
                pnl_mask_script=config.pnl_mask_script,
                pnl_mask_model_dir=config.pnl_mask_model_dir,
                pnl_mask_ants_bin_dir=config.pnl_mask_ants_bin_dir,
                pnl_mask_route=config.pnl_mask_route,
                output_root=output_root,
                selected_targets=tuple(run_targets),  # LE-10
            )
        )
        input_validation_path = validation.report_path
        if 'validation' in run_targets or not validation.passed:
            tasks.append(ProductTaskRecord(
                name="validation",
                status=validation.status,
                reason=f"errors={validation.error_count}; warnings={validation.warning_count}",
                manifest_path=validation.report_path,
                qc_path=validation.report_path,
            ))
        if config.execute and not validation.passed:
            errors = [issue for issue in validation.messages if issue.level == 'error']
            invalid_data = any(issue.category in {'file', 'dwi', 'gradient', 'brain_mask'} for issue in errors)
            for target in run_targets:
                if (invalid_data and target in dwi_targets) or (
                        target == 'preprocessing' and any(issue.category == 'metadata' for issue in errors)):
                    reason = 'Input validation failed: ' + '; '.join(issue.message for issue in errors)
                    if mask_failure and any(issue.category == 'brain_mask' or 'mask' in issue.message.lower()
                                            for issue in errors):
                        reason = mask_failure + ' ' + reason
                    input_blocked_targets[target] = reason
                    tasks.append(ProductTaskRecord(name=_task_name_for_target(target, config), status='blocked',
                                                   reason=reason, qc_path=validation.report_path))
            run_targets = tuple(target for target in run_targets if target not in input_blocked_targets)

    if config.execute and config.preprocessing_pe_block:
        # W2b rule 4 (T1 D1), decided once at the entry point (F3): preprocessing that would run with no PE direction
        # blocks the run before any stage. The selected products that use the DWI are blocked with it, in every
        # tracking variant: they must not silently use the raw DWI instead.
        pe_block = config.preprocessing_pe_block
        for target in run_targets:
            if target != "preprocessing" and target not in dwi_targets:
                continue
            reason = pe_block if target == "preprocessing" else "Not run: preprocessing is blocked. " + pe_block
            input_blocked_targets[target] = reason
            tasks.append(ProductTaskRecord(name=_task_name_for_target(target, config), status="blocked", reason=reason))
        run_targets = tuple(target for target in run_targets if target not in input_blocked_targets)
        _emit("[Orchestrator] " + pe_block, log)

    input_seconds = time.monotonic() - input_started
    execution_started = time.monotonic()
    if "preprocessing" in run_targets:
        preprocessing_outputs = _preprocessing_outputs(subject_root, config.subject_id, output_root)
        if config.resume and _preprocessing_complete(subject_root, config.subject_id, output_root, config=config):
            published_preproc = _publish_preprocessing_outputs(preprocessing_outputs, layout, config.subject_id)
            tasks.append(
                ProductTaskRecord(
                    name="preprocessing.dwi",
                    status="skipped",
                    reason="completed outputs found",
                    manifest_path=preprocessing_outputs["manifest"],
                    qc_path=preprocessing_outputs["qc"],
                    outputs=published_preproc,
                )
            )
        elif not config.execute:
            tasks.append(ProductTaskRecord(name="preprocessing.dwi", status="planned", reason="execute=False"))
        elif any(not path.is_file() for path in raw.values()):
            missing = [label for label, path in raw.items() if not path.is_file()]
            tasks.append(ProductTaskRecord(name="preprocessing.dwi", status="blocked", reason="missing raw input: " + ", ".join(missing)))
        else:
            from preprocessing import run_dwi_preprocessing

            preproc_disk_warn = _disk_space_warning(
                raw["dwi"], ("preprocessing",), config.select_streamlines, layout.outputs, config=config
            )
            if preproc_disk_warn:
                _emit("[Orchestrator] WARNING: " + preproc_disk_warn, log)
            _emit("[Orchestrator] Running DWI preprocessing", log)
            result = run_dwi_preprocessing(
                _preprocessing_config(config, subject_root, layout.stage_cache("00_preprocessing"), mask_supplied=had_user_mask),
                log=log,
            )
            published_preproc = _publish_preprocessing_outputs(
                {
                    "dwi": result.final_dwi_path,
                    "bval": result.final_bval_path,
                    "bvec": result.final_bvec_path,
                    "mask": result.final_mask_path,
                },
                layout,
                config.subject_id,
            )
            tasks.append(
                ProductTaskRecord(
                    name="preprocessing.dwi",
                    status="completed" if result.status in {"completed", "cached"} else result.status,
                    # W2b: the result-panel text holds the PE and readout values with their sources, the flags and the
                    # conflict warnings (the same mechanism as the iFW "TE ... from ...").
                    reason=("cached outputs reused; " if result.status == "cached" else "")
                    + (result.acquisition.summary_text() if result.acquisition is not None else ""),
                    manifest_path=result.manifest_path,
                    qc_path=result.qc_path,
                    outputs=published_preproc,
                )
            )

    preprocessing_outputs = _preprocessing_outputs(subject_root, config.subject_id, output_root)
    analysis_inputs = _resolve_analysis_inputs(subject_root, config.subject_id, output_root)
    if "preprocessing" not in run_targets and dwi_targets.difference({"preprocessing"}).intersection(run_targets) \
            and not _preprocessing_complete(subject_root, config.subject_id, output_root):
        # W2b (T1 D1): one decision for the whole run; the log (and the run record) say which input the stages used.
        from shared.pipeline import NO_CURRENT_PREPROCESSING_MESSAGE
        _emit("[Orchestrator] " + NO_CURRENT_PREPROCESSING_MESSAGE, log)
    segmentation = _resolve_segmentation(subject_root, output_root)
    parcellation = _resolve_parcellation(subject_root, config.subject_id, output_root)
    model_assets_dir = config.model_assets_dir.expanduser().resolve() if config.model_assets_dir is not None else None
    atlas_t2 = config.atlas_t2.expanduser().resolve() if config.atlas_t2 is not None else _default_atlas_t2(model_assets_dir)
    segmentation_outputs = _segmentation_outputs(subject_root, output_root)
    parcellation_outputs = _parcellation_outputs(subject_root, config.subject_id, output_root)
    surface_outputs = _surface_outputs(subject_root, config.subject_id, output_root)
    micro_outputs = _microstructure_dti_outputs(subject_root, config.subject_id, output_root)
    stage_dirs = _run_stage_dirs(layout, run_name, subject_root, output_root)
    csd_dir = stage_dirs["csd_dir"]
    tractogram_dir = stage_dirs["tractogram_dir"]
    dti_tractogram_dir = stage_dirs["dti_tractogram_dir"]
    wmql_dir = stage_dirs["wmql_dir"]
    saf_dir = stage_dirs["saf_dir"]
    wma_dir = stage_dirs["wma_dir"]
    tractcloud_dir = stage_dirs["tractcloud_dir"]
    connectome_dir = stage_dirs["connectome_dir"]
    sift2_connectome_dir = stage_dirs["sift2_connectome_dir"]
    csd_qc = csd_dir / "csd_act_qc.json"
    dti_stem = f"{config.subject_id}-dti-deterministic"
    dti_qc = dti_tractogram_dir / f"{dti_stem}_qc.json"
    dti_manifest = dti_tractogram_dir / f"{dti_stem}_manifest.json"
    csd_opts = _effective_csd_act_options(config)
    csd_tractogram = tractogram_dir / f"{config.subject_id}_csd_act_{csd_opts['algorithm'].lower()}.tck"
    csd_tractogram_trk = csd_tractogram.with_suffix(".trk")
    csd_tractogram_vtk = csd_tractogram.with_suffix(".vtk")
    sift2_weights = csd_tractogram.with_name(f"{csd_tractogram.stem}_sift2_weights.txt")
    dti_tractogram_trk = dti_tractogram_dir / f"{dti_stem}.trk"
    tractogram = csd_tractogram if primary_tractography_backend == "csd_act" else dti_tractogram_trk
    tractogram_trk = csd_tractogram_trk if primary_tractography_backend == "csd_act" else dti_tractogram_trk
    from tractography.ukf import paths as ukf_paths
    ukf_dir = stage_dirs["ukf_dir"]
    ukf_outputs = ukf_paths(config.subject_id, ukf_dir)
    if primary_tractography_backend == 'ukf':
        tractogram, tractogram_trk = ukf_outputs['tractogram'], ukf_outputs['tractogram_trk']
    current_vtk = (tractogram if primary_tractography_backend == 'ukf' else
                   dti_tractogram_trk.with_suffix('.vtk') if primary_tractography_backend == 'dti_det' else
                   csd_tractogram_vtk)
    saf_tractogram = saf_dir / "SAF.tck"
    if config.wma_input_tractography is not None:
        wma_input_tractography = _resolve_wma_input_tractography(
            subject_root,
            config.wma_input_tractography,
            output_root=output_root,
        )
    else:
        wma_input_tractography = _resolve_wma_input_tractography(
            subject_root,
            None,
            output_root=output_root,
        )
    wma_on_selected_source = _wma_on_selected_source(config)
    if primary_tractography_backend == 'ukf' and config.wma_input_tractography is None:
        wma_input_tractography = tractogram
    elif config.bundle_tractography_backend or wma_on_selected_source:
        wma_input_tractography = current_vtk
    tractcloud_input_tractography = _resolve_bundle_input_tractography(
        subject_root,
        config.tractcloud_input_tractography,
        output_root=output_root,
        run_name=run_name,
        current_run_tractography=current_vtk,
        require_current_run=True,
        allow_planned_current_run=True,
    )
    ddseg_device = config.ddseg_device
    if ddseg_device == "auto" and (not config.execute or not {"segmentation", "parcellation"} & set(run_targets)):
        ddseg_device = "not_resolved_execute_false" if {"segmentation", "parcellation"} & set(run_targets) else "not_resolved_target_not_run"
    surface_device = config.surface_device
    if surface_device == "auto" and (not config.execute or "surface" not in run_targets):
        surface_device = "not_resolved_execute_false" if "surface" in run_targets else "not_resolved_target_not_run"
    tractcloud_device = _resolved_tractcloud_device_for_execution(
        config.tractcloud_device,
        execute=config.execute,
        target_will_run="tractcloud" in run_targets,
    )

    micro_stage_dir = layout.stage_cache("02_microstructure")
    dti_ran_before_parcellation = False
    dti_task_index: Optional[int] = None
    dti_failed_reason: Optional[str] = None
    if "microstructure" in run_targets:
        micro_outputs = _microstructure_dti_outputs(subject_root, config.subject_id, output_root)
        freewater_outputs = _microstructure_freewater_outputs(subject_root, config.subject_id, output_root)
        noddi_outputs = _microstructure_noddi_outputs(subject_root, config.subject_id, output_root)
        # K6: when a parcellation is available now (and won't be newly generated later in this run),
        # outputs without ROI statistics are not complete.
        roi_json_path = micro_outputs.get("roi_stats_json") or (
            micro_stage_dir / "regional_microstructure" / f"{config.subject_id}_ROIWise-Microstructure.json"
        )
        roi_statistics_missing = parcellation is not None and not roi_json_path.is_file()
        if (config.resume and not roi_statistics_missing
                and _microstructure_dti_complete(subject_root, config.subject_id, output_root, fit_method=config.microstructure_fit_method)):
            published_dti = _publish_microstructure_dti_outputs(micro_outputs, layout, config.subject_id)
            dti_task_index = len(tasks)
            tasks.append(
                ProductTaskRecord(
                    name="microstructure.dti",
                    status="skipped",
                    reason="completed DTI microstructure outputs found",
                    regional_statistics=regional_statistics_note(parcellation, log),  # K6: keep the C8 status on resume
                    manifest_path=micro_outputs["manifest"],
                    qc_path=micro_outputs["qc"],
                    outputs=published_dti,
                )
            )
            dti_ran_before_parcellation = parcellation is None
        elif not config.execute:
            dti_task_index = len(tasks)
            tasks.append(ProductTaskRecord(name="microstructure.dti", status="planned", reason="execute=False"))
        elif any(not path.is_file() for path in raw.values()):
            missing = [label for label, path in raw.items() if not path.is_file()]
            dti_task_index = len(tasks)
            tasks.append(ProductTaskRecord(name="microstructure.dti", status="blocked", reason="missing raw input: " + ", ".join(missing)))
        else:
            from microstructure import MicrostructureConfig, run_microstructure
            from shared.pipeline import ensure_native_dti_bundle, find_subject_root, resolve_preprocessed_input_bundle

            _emit("[Orchestrator] Running Microstructure DTI", log)
            task_started = _start_task_timer("Microstructure DTI", log)
            try:
                raw_bundle = find_subject_root(
                    subject_root,
                    config.subject_id,
                    brain_mask_config=selected_mask_config,
                    output_root=output_root,
                )
                analysis_input_bundle = resolve_preprocessed_input_bundle(raw_bundle, output_root=output_root)
                native_bundle = ensure_native_dti_bundle(
                    analysis_input_bundle,
                    fit_method=config.microstructure_fit_method,
                    # This shared cache is keyed by its own input manifest. A fresh
                    # product run must not force an unrelated Slicer CLI rebuild.
                    reuse=True,
                    log=log,
                )
                result = run_microstructure(
                    MicrostructureConfig(
                        subject_id=config.subject_id,
                        raw_input_bundle=analysis_input_bundle,
                        native_bundle=native_bundle,
                        output_dir=micro_stage_dir,
                        roi_label_map=parcellation,
                        run_free_water=False,
                        run_noddi=False,
                        free_water_chunk_size=config.microstructure_free_water_chunk_size,
                        free_water_engine=config.microstructure_free_water_engine,
                        free_water_n_jobs=config.microstructure_free_water_n_jobs,
                        free_water_vox_per_chunk=config.microstructure_free_water_vox_per_chunk,
                        free_water_max_fraction_for_tissue=config.microstructure_free_water_max_fraction_for_tissue,
                        free_water_device=_stage_compute_device(config),
                        noddi_device=_stage_compute_device(config),
                        force_recompute=not config.resume,
                    ),
                    log=log,
                )
            except ValueError:
                raise
            except Exception as exc:
                if "microstructure" not in config.target_required_by:
                    raise
                dti_failed_reason = stage_failure_text("microstructure", exc, output_root)
                dti_task_index = len(tasks)
                tasks.append(
                    ProductTaskRecord(
                        name="microstructure.dti",
                        status="failed",
                        reason=dti_failed_reason,
                    )
                )
                _emit(
                    f"[Orchestrator] Microstructure DTI failed; independent stages can continue: "
                    f"{dti_failed_reason}",
                    log,
                )
            else:
                _finish_task_timer("Microstructure DTI", task_started, log)
                raw_dti_outputs = {
                    "fa": result.fa_path,
                    "md": result.md_path,
                    "ad": result.ad_path,
                    "rd": result.rd_path,
                    "l1": result.l1_path,
                    "l2": result.l2_path,
                    "l3": result.l3_path,
                    "trace": result.trace_path,
                    "dec": getattr(result, "dec_path", None),
                    "roi_stats_csv": result.roi_stats_csv_path,
                    "roi_stats_json": result.roi_stats_json_path,
                }
                published_dti = _publish_microstructure_dti_outputs(raw_dti_outputs, layout, config.subject_id)
                dti_task_index = len(tasks)
                tasks.append(
                    ProductTaskRecord(
                        name="microstructure.dti",
                        status="completed",
                        regional_statistics=regional_statistics_note(parcellation, log),
                        manifest_path=micro_stage_dir / "manifest.json",
                        qc_path=micro_stage_dir / "dti" / "dti_qc.json",
                        outputs=published_dti,
                    )
                )
                dti_ran_before_parcellation = parcellation is None

    if "segmentation" in run_targets:
        if config.resume and _segmentation_complete(subject_root, output_root):
            published_seg = _publish_segmentation_outputs(segmentation_outputs, layout)
            tasks.append(
                ProductTaskRecord(
                    name="segmentation.ddseg",
                    status="skipped",
                    reason="completed outputs found",
                    qc_path=segmentation_outputs["qc"] if segmentation_outputs["qc"].is_file() else None,
                    outputs=published_seg,
                )
            )
        elif not config.execute:
            tasks.append(ProductTaskRecord(name="segmentation.ddseg", status="planned", reason="execute=False"))
        elif dti_failed_reason is not None:
            tasks.append(ProductTaskRecord(name="segmentation.ddseg", status="blocked", reason=f"DTI prerequisite failed: {dti_failed_reason}"))
        elif any(not path.is_file() for path in raw.values()):
            missing = [label for label, path in raw.items() if not path.is_file()]
            tasks.append(ProductTaskRecord(name="segmentation.ddseg", status="blocked", reason="missing raw input: " + ", ".join(missing)))
        else:
            from anatomy.segmentation.config import DDSegConfig
            from anatomy.segmentation.pipeline import run_ddseg
            from shared.pipeline import ensure_native_dti_bundle

            _emit("[Orchestrator] Running DDSeg", log)
            task_started = _start_task_timer("DDSeg", log)
            raw_bundle = _anatomy_input_bundle(subject_root, config.subject_id, output_root, selected_mask_config)
            _emit(f"[Orchestrator] DDSeg input DWI: {raw_bundle.dwi_path}", log)
            native_bundle = ensure_native_dti_bundle(raw_bundle, fit_method="ls", reuse=True, log=log)
            seg_stage_dir = layout.stage_cache("01_anatomical_priors/tissue_segmentation")
            run_ddseg(
                DDSegConfig(
                    input_mask_nii=raw_bundle.mask_path,
                    parameter_type="DTI",
                    output_folder=seg_stage_dir,
                    weights_dir=_default_ddseg_weights(model_assets_dir),
                    dti_feature_dir=native_bundle.bundle_dir,
                    device=ddseg_device,
                    source_dwi=raw_bundle.dwi_path,
                )
            )
            native_record = _read_json(native_bundle.manifest_path)
            _write_anatomy_source(seg_stage_dir / 'ddseg_source.json', raw_bundle, native_record.get('source_files'),
                                  tensor_key=native_record)  # G3b: the bundle key this DDSeg run read
            _finish_task_timer("DDSeg", task_started, log)
            segmentation_outputs = _segmentation_outputs(subject_root, output_root)
            published_seg = _publish_segmentation_outputs(segmentation_outputs, layout)
            tasks.append(
                ProductTaskRecord(
                    name="segmentation.ddseg",
                    status="completed",
                    qc_path=segmentation_outputs["qc"] if segmentation_outputs["qc"].is_file() else None,
                    outputs=published_seg,
                )
            )
            segmentation = _resolve_segmentation(subject_root, output_root)

    if "parcellation" in run_targets:
        if config.resume and _parcellation_complete(subject_root, config.subject_id, output_root):
            published_parcel = _publish_parcellation_outputs(parcellation_outputs, layout, config.subject_id)
            tasks.append(
                ProductTaskRecord(
                    name="parcellation.ddparcel",
                    status="skipped",
                    reason="completed outputs found",
                    qc_path=parcellation_outputs["wmparc"].parent / "ddparcel_qc.json",
                    outputs=published_parcel,
                )
            )
        elif not config.execute:
            tasks.append(ProductTaskRecord(name="parcellation.ddparcel", status="planned", reason="execute=False"))
        elif dti_failed_reason is not None:
            tasks.append(ProductTaskRecord(name="parcellation.ddparcel", status="blocked", reason=f"DTI prerequisite failed: {dti_failed_reason}"))
        elif not atlas_t2.is_file():
            tasks.append(ProductTaskRecord(name="parcellation.ddparcel", status="blocked", reason=f"missing atlas T2: {atlas_t2}"))
        elif any(not path.is_file() for path in raw.values()):
            missing = [label for label, path in raw.items() if not path.is_file()]
            tasks.append(ProductTaskRecord(name="parcellation.ddparcel", status="blocked", reason="missing raw input: " + ", ".join(missing)))
        else:
            from anatomy.parcellation import DDParcelRegisteredConfig, run_ddparcel_from_registered_bundle
            from shared.pipeline import ensure_registered_dti_bundle

            strict_mem = os.environ.get("SLICERDSPACE_STRICT_MEMORY_PREFLIGHT", "").strip().lower() in {"1", "true", "yes"}
            parcel_mem_level, parcel_mem_msg = _ddparcel_host_memory_preflight(strict=strict_mem)
            if parcel_mem_level == "block":
                _emit("[Orchestrator] BLOCKED: " + parcel_mem_msg, log)
                tasks.append(
                    ProductTaskRecord(
                        name="parcellation.ddparcel",
                        status="blocked",
                        reason=parcel_mem_msg,
                    )
                )
            else:
                _emit("[Orchestrator] Running DDParcel", log)
                if parcel_mem_level == "critical":
                    _emit("[Orchestrator] CRITICAL MEMORY WARNING: " + parcel_mem_msg, log)
                elif parcel_mem_level == "warn":
                    _emit("[Orchestrator] WARNING: " + parcel_mem_msg, log)
                task_started = _start_task_timer("DDParcel", log)
                raw_bundle = _anatomy_input_bundle(subject_root, config.subject_id, output_root, selected_mask_config)
                _emit(f"[Orchestrator] DDParcel input DWI: {raw_bundle.dwi_path}", log)
                registered = ensure_registered_dti_bundle(
                    raw_bundle,
                    atlas_t2=atlas_t2,
                    fit_method="wls",
                    reuse=True,
                    log=log,
                )
                parcel_stage_dir = layout.stage_cache("01_anatomical_priors/brain_parcellation")
                run_ddparcel_from_registered_bundle(
                    DDParcelRegisteredConfig(
                        subject_id=config.subject_id,
                        registered_bundle=registered,
                        output_dir=parcel_stage_dir,
                        native_mask=raw_bundle.mask_path,
                        weights_dir=model_asset_path(
                            "parcellation/weights",
                            repo_root=_repo_root(),
                            explicit_root=model_assets_dir,
                        ),
                        device=ddseg_device,
                        force_recompute=not config.resume,
                    ),
                    log=log,
                )
                _write_anatomy_source(parcel_stage_dir / "ddparcel_source.json", raw_bundle,
                    _read_json(registered.manifest_path).get('native_bundle', {}).get('manifest', {}).get('source_files'))
                _finish_task_timer("DDParcel", task_started, log)
                parcellation_outputs = _parcellation_outputs(subject_root, config.subject_id, output_root)
                published_parcel = _publish_parcellation_outputs(parcellation_outputs, layout, config.subject_id)
                tasks.append(
                    ProductTaskRecord(
                        name="parcellation.ddparcel",
                        status="completed",
                        qc_path=parcel_stage_dir / "ddparcel_qc.json",
                        outputs=published_parcel,
                    )
                )
                parcellation = _resolve_parcellation(subject_root, config.subject_id, output_root)

    ddseg_world_qc_state: dict[str, Optional[str]] = {}

    def ddseg_world_qc_gate() -> Optional[str]:
        """Run the DDSeg/DDParcel world-space gate once per invocation; return a failure reason."""

        if "failure" not in ddseg_world_qc_state:
            seg_stage_dir = _ddseg_stage_dir(layout)
            world_qc_path = seg_stage_dir / "ddseg_world_qc.json"
            if segmentation is not None and segmentation.parent not in {seg_stage_dir, layout.tissue_segmentation}:
                world_qc_path = layout.run_metadata / "anatomy_world_qc" / "ddseg_world_qc.json"
            ddseg_world_qc_state["failure"] = _run_ddseg_world_qc_gate(
                config,
                segmentation,
                parcellation,
                world_qc_path,
                tasks,
                log,
            )
        return ddseg_world_qc_state["failure"]

    if any(
        task.name in {"segmentation.ddseg", "parcellation.ddparcel"} and task.status == "completed" for task in tasks
    ):
        ddseg_world_qc_gate()

    if "surface" in run_targets:
        if config.resume and _surface_complete(subject_root, config.subject_id, output_root, config=config):
            surf_stage_dir = _ddsurfer_stage_dir(layout)
            published_surf = _publish_surface_outputs(surf_stage_dir, surface_outputs, layout, config.subject_id)
            tasks.append(
                ProductTaskRecord(
                    name="surface.ddsurfer",
                    status="skipped",
                    reason="completed outputs found",
                    manifest_path=surf_stage_dir / "surface_manifest.json",
                    qc_path=surf_stage_dir / "surface_qc.json",
                    outputs=published_surf,
                )
            )
        elif not config.execute:
            tasks.append(ProductTaskRecord(name="surface.ddsurfer", status="planned", reason="execute=False"))
        elif (surface_gpu := _surface_gpu_decision(config))[0] == "block":  # LE-3
            tasks.append(ProductTaskRecord(name="surface.ddsurfer", status="blocked", reason=surface_gpu[1]))
        else:
            if surface_gpu[0] == "cpu":
                surface_device = "cpu"  # this run only; the configured device stays "auto"
                _emit("[Orchestrator] " + surface_gpu[1], log)
            from anatomy.surface import SurfaceConfig, inspect_surface_resources, run_surface

            surf_stage_dir = layout.stage_cache("01_anatomical_priors/cortical_surface")
            surface_config = SurfaceConfig(
                subject_id=config.subject_id,
                subject_root=subject_root,
                output_dir=surf_stage_dir,
                predict_mode="all",
                device=surface_device,
                model_assets_dir=model_assets_dir,
                registration_atlas=_resolve_optional_path(config.surface_atlas_t2),
                python_bin=_optional_interpreter(config.surface_python_bin),
                precision=config.surface_precision,
                cpu_threads=config.surface_cpu_threads,
                max_gpu_gib=config.surface_max_gpu_gib,
                resume=config.resume,
                reuse_shared_preprocessing=True,
                execute=True,
                input_bundle=(
                    _anatomy_input_bundle(subject_root, config.subject_id, output_root, selected_mask_config)
                    if not any(not path.is_file() for path in raw.values())
                    else None
                ),
            )
            resources = inspect_surface_resources(surface_config)
            if not resources["available"]:
                missing = resources.get("missing", [])
                tasks.append(
                    ProductTaskRecord(
                        name="surface.ddsurfer",
                        status="blocked",
                        reason="missing DDSurfer resources: " + ", ".join(str(item) for item in missing),
                    )
                )
            elif dti_failed_reason is not None:
                tasks.append(ProductTaskRecord(name="surface.ddsurfer", status="blocked", reason=f"DTI prerequisite failed: {dti_failed_reason}"))
            elif any(not path.is_file() for path in raw.values()):
                missing = [label for label, path in raw.items() if not path.is_file()]
                tasks.append(ProductTaskRecord(name="surface.ddsurfer", status="blocked", reason="missing raw input: " + ", ".join(missing)))
            else:
                _emit("[Orchestrator] Running DDSurfer surface", log)
                task_started = _start_task_timer("DDSurfer surface", log)
                from anatomy.surface.pipeline import (
                    prepare_shared_registered_bundle, record_surface_failure, uses_shared_raw_route)
                from shared.cohort_schedule import cohort_active

                # S1 (cohort mode only): native_dti and registered_dti get their own admissions, outside the surface one.
                # Outside cohort mode the preparation stays inside run_surface (the 121345b path).
                if cohort_active() and uses_shared_raw_route(surface_config):
                    prepare_started = time.monotonic()
                    try:
                        prepare_shared_registered_bundle(surface_config, resources, log)
                    except Exception as exc:  # R1: same failed records as run_surface
                        raise record_surface_failure(surface_config, resources, exc, prepare_started) from exc
                result = run_surface(surface_config, log=log)
                _finish_task_timer("DDSurfer surface", task_started, log)
                published_surf = _publish_surface_outputs(surf_stage_dir, result.generated_models, layout, config.subject_id)
                tasks.append(
                    ProductTaskRecord(
                        name="surface.ddsurfer",
                        status="completed",
                        manifest_path=result.manifest_path,
                        qc_path=result.qc_path,
                        outputs=published_surf,
                    )
                )

    if "surface_postprocess" in run_targets:
        postprocess_outputs = _surface_postprocess_outputs(subject_root, config.subject_id, output_root)
        if config.resume and not config.postprocess_force and _surface_postprocess_complete(
            subject_root,
            config.subject_id,
            output_root,
            mode=config.postprocess_mode,
            native_dir=_resolve_optional_path(config.postprocess_native_dir),
            atlases=config.postprocess_atlases,
            runtime=_resolve_optional_path(config.postprocess_runtime),
            freesurfer_home=_resolve_optional_path(config.postprocess_freesurfer_home),
        ):
            published_morph = _publish_surface_postprocess_outputs(
                postprocess_outputs["manifest"].parent,
                postprocess_outputs["stats"].parent,
                layout,
                mode=config.postprocess_mode,
                atlases=config.postprocess_atlases,
            )
            tasks.append(
                ProductTaskRecord(
                    name="surface.ddsurfer_postprocess",
                    status="skipped",
                    reason="completed outputs found",
                    manifest_path=postprocess_outputs["manifest"],
                    qc_path=postprocess_outputs["qc"],
                    outputs=published_morph,
                )
            )
        elif not config.execute:
            tasks.append(ProductTaskRecord(name="surface.ddsurfer_postprocess", status="planned", reason="execute=False"))
        else:
            from anatomy.surface import DDSurferPostprocessConfig, run_ddsurfer_postprocess

            explicit_native_dir = _resolve_optional_path(config.postprocess_native_dir)
            explicit_mri_dir = _resolve_optional_path(config.postprocess_mri_dir)
            native_dir = explicit_native_dir or _surface_postprocess_native_dir(
                subject_root,
                config.subject_id,
                output_root,
            )
            mri_dir = explicit_mri_dir or _ddparcel_stage_dir(layout)
            if not mri_dir.is_dir():
                mri_dir = layout.anatomy_input_dir("ddparcel")
            if explicit_native_dir is not None and not explicit_native_dir.is_dir():
                tasks.append(
                    ProductTaskRecord(
                        name="surface.ddsurfer_postprocess",
                        status="blocked",
                        reason="invalid explicit postprocess inputs: postprocess_native_dir",
                    )
                )
            elif explicit_mri_dir is not None and not explicit_mri_dir.is_dir():
                tasks.append(
                    ProductTaskRecord(
                        name="surface.ddsurfer_postprocess",
                        status="blocked",
                        reason="invalid explicit postprocess inputs: postprocess_mri_dir",
                    )
                )
            elif not _surface_postprocess_native_ready(native_dir, config.subject_id, config.postprocess_mode):
                tasks.append(
                    ProductTaskRecord(
                        name="surface.ddsurfer_postprocess",
                        status="blocked",
                        reason="missing DDSurfer *_orig.stl inputs; run Surface or provide postprocess_native_dir",
                    )
                )
            elif (config.postprocess_backend_root is not None or
                  not any((native_dir / f'{hemi}.white.obj').is_file() for hemi in ('lh', 'rh'))) and _surface_postprocess_wmparc_path(config.subject_id, mri_dir) is None:
                tasks.append(
                    ProductTaskRecord(
                        name="surface.ddsurfer_postprocess",
                        status="blocked",
                        reason="missing DDSurfer wmparc input; run Parcellation or provide postprocess_mri_dir",
                    )
                )
            else:
                _emit("[Orchestrator] Running DDSurfer postprocess", log)
                result = run_ddsurfer_postprocess(
                    DDSurferPostprocessConfig(
                        subject_id=config.subject_id,
                        subject_root=subject_root,
                        native_dir=native_dir,
                        mri_dir=mri_dir,
                        output_root=subject_layout(subject_root, output_root=output_root).outputs,
                        backend_root=_resolve_optional_path(config.postprocess_backend_root),
                        mode=config.postprocess_mode,
                        python_bin=_optional_interpreter(config.postprocess_python_bin),
                        freesurfer_home=_resolve_optional_path(config.postprocess_freesurfer_home),
                        runtime=_resolve_optional_path(config.postprocess_runtime),
                        license_file=_resolve_optional_path(config.postprocess_license_file),
                        atlases=config.postprocess_atlases,
                        force=bool(config.postprocess_force),
                    ),
                    log=log,
                )
                postprocess_complete = _surface_postprocess_complete(
                    subject_root,
                    config.subject_id,
                    output_root,
                    mode=config.postprocess_mode,
                    native_dir=native_dir,
                    atlases=config.postprocess_atlases,
                    runtime=_resolve_optional_path(config.postprocess_runtime),
                    freesurfer_home=_resolve_optional_path(config.postprocess_freesurfer_home),
                )
                tasks.append(
                    ProductTaskRecord(
                        name="surface.ddsurfer_postprocess",
                        status="completed" if postprocess_complete else "failed",
                        reason="" if postprocess_complete else "DDSurfer postprocess did not produce all required non-empty MRI/surface outputs",
                        manifest_path=result.manifest_path,
                        qc_path=result.qc_path,
                        outputs=_publish_surface_postprocess_outputs(
                            result.structural_root,
                            result.stats_root,
                            layout,
                            mode=config.postprocess_mode,
                            atlases=config.postprocess_atlases,
                        ),
                    )
                )

    if "microstructure" in run_targets and config.execute and dti_ran_before_parcellation and parcellation is not None:
        # K6/C8: DTI ran ahead of anatomical priors so DDSeg/DDParcel/DDSurfer reuse native DTI
        # and users see DTI running explicitly; now that parcellation is available, populate ROI stats.
        micro_outputs = _microstructure_dti_outputs(subject_root, config.subject_id, output_root)
        roi_json_path = micro_outputs.get("roi_stats_json") or (
            micro_stage_dir / "regional_microstructure" / f"{config.subject_id}_ROIWise-Microstructure.json"
        )
        if not config.resume or not roi_json_path.is_file():
            from microstructure import MicrostructureConfig, run_microstructure
            from shared.pipeline import ensure_native_dti_bundle, find_subject_root, resolve_preprocessed_input_bundle

            raw_bundle = find_subject_root(
                subject_root,
                config.subject_id,
                brain_mask_config=selected_mask_config,
                output_root=output_root,
            )
            analysis_input_bundle = resolve_preprocessed_input_bundle(raw_bundle, output_root=output_root)
            native_bundle = ensure_native_dti_bundle(
                analysis_input_bundle,
                fit_method=config.microstructure_fit_method,
                reuse=True,
                log=log,
            )
            result = run_microstructure(
                MicrostructureConfig(
                    subject_id=config.subject_id,
                    raw_input_bundle=analysis_input_bundle,
                    native_bundle=native_bundle,
                    output_dir=micro_stage_dir,
                    roi_label_map=parcellation,
                    run_free_water=False,
                    run_noddi=False,
                    free_water_chunk_size=config.microstructure_free_water_chunk_size,
                    free_water_engine=config.microstructure_free_water_engine,
                    free_water_n_jobs=config.microstructure_free_water_n_jobs,
                    free_water_vox_per_chunk=config.microstructure_free_water_vox_per_chunk,
                    free_water_max_fraction_for_tissue=config.microstructure_free_water_max_fraction_for_tissue,
                    free_water_device=_stage_compute_device(config),
                    noddi_device=_stage_compute_device(config),
                    force_recompute=False,
                ),
                log=log,
            )
            raw_dti_outputs = {
                "fa": result.fa_path,
                "md": result.md_path,
                "ad": result.ad_path,
                "rd": result.rd_path,
                "l1": result.l1_path,
                "l2": result.l2_path,
                "l3": result.l3_path,
                "trace": result.trace_path,
                "dec": getattr(result, "dec_path", None),
                "roi_stats_csv": result.roi_stats_csv_path,
                "roi_stats_json": result.roi_stats_json_path,
            }
            published_dti = _publish_microstructure_dti_outputs(raw_dti_outputs, layout, config.subject_id)
            if dti_task_index is not None and 0 <= dti_task_index < len(tasks):
                prev = tasks[dti_task_index]
                tasks[dti_task_index] = replace(
                    prev,
                    status="completed",
                    regional_statistics=regional_statistics_note(parcellation, log),
                    outputs=published_dti,
                )

    parallel_tasks = {}
    parallel_targets = tuple(target for target in run_targets
        if target in {'microstructure_freewater','microstructure_noddi','microstructure_dki'}
        and (plan_by_target.get(target) is None or plan_by_target[target].status != 'blocked'))
    if config.execute and config.max_parallel_models > 1 and len(parallel_targets) > 1:
        parallel_tasks = _parallel_model_products(config,parallel_targets,parcellation,log)

    if "microstructure_freewater" in run_targets:
        freewater_outputs = _microstructure_freewater_outputs(subject_root, config.subject_id, output_root)
        if 'microstructure_freewater' in parallel_tasks:
            tasks.append(parallel_tasks['microstructure_freewater'])
        elif config.resume and _microstructure_freewater_complete(subject_root, config.subject_id, output_root, config=config):
            published_fw = _publish_microstructure_freewater_outputs(freewater_outputs, layout, config.subject_id)
            tasks.append(
                ProductTaskRecord(
                    name="microstructure.freewater",
                    status="skipped",
                    reason="completed Free Water outputs found",
                    manifest_path=freewater_outputs["manifest"],
                    qc_path=freewater_outputs["qc"],
                    outputs=published_fw,
                )
            )
        elif not config.execute:
            tasks.append(ProductTaskRecord(name="microstructure.freewater", status="planned", reason="execute=False"))
        elif any(not path.is_file() for path in raw.values()):
            missing = [label for label, path in raw.items() if not path.is_file()]
            tasks.append(ProductTaskRecord(name="microstructure.freewater", status="blocked", reason="missing raw input: " + ", ".join(missing)))
        elif fw_ineligible := _free_water_ineligible(_resolve_analysis_inputs(subject_root, config.subject_id, output_root)):  # T-N3
            tasks.append(ProductTaskRecord(name="microstructure.freewater", status="blocked", reason=fw_ineligible))
        else:
            from microstructure import MicrostructureConfig, run_microstructure
            from shared.pipeline import ensure_native_dti_bundle, find_subject_root, resolve_preprocessed_input_bundle

            _emit("[Orchestrator] Running Microstructure Free Water", log)
            raw_bundle = find_subject_root(
                subject_root,
                config.subject_id,
                brain_mask_config=selected_mask_config,
                output_root=output_root,
            )
            analysis_input_bundle = resolve_preprocessed_input_bundle(raw_bundle, output_root=output_root)
            native_bundle = ensure_native_dti_bundle(
                analysis_input_bundle,
                fit_method=config.microstructure_fit_method,
                reuse=True,
                log=log,
            )
            result = run_microstructure(
                MicrostructureConfig(
                    subject_id=config.subject_id,
                    raw_input_bundle=analysis_input_bundle,
                    native_bundle=native_bundle,
                    output_dir=micro_stage_dir,
                    roi_label_map=parcellation,
                    run_free_water=True,
                    run_noddi=False,
                    free_water_chunk_size=config.microstructure_free_water_chunk_size,
                    free_water_engine=config.microstructure_free_water_engine,
                    free_water_n_jobs=config.microstructure_free_water_n_jobs,
                    free_water_vox_per_chunk=config.microstructure_free_water_vox_per_chunk,
                    free_water_max_fraction_for_tissue=config.microstructure_free_water_max_fraction_for_tissue,
                    free_water_device=_stage_compute_device(config),
                    noddi_device=_stage_compute_device(config),
                    force_recompute=not config.resume,
                ),
                log=log,
            )
            published_fw = _publish_microstructure_freewater_outputs(
                {
                    "fwf": result.fwf_path,
                    "fw_fa": result.fw_tissue_fa_path,
                    "fw_md": result.fw_tissue_md_path,
                    "valid_mask": result.fw_tissue_valid_mask_path,
                    "qc": result.free_water_qc_path,
                },
                layout,
                config.subject_id,
            )
            tasks.append(
                ProductTaskRecord(
                    name="microstructure.freewater",
                    status="completed",
                    manifest_path=freewater_outputs["manifest"],
                    qc_path=result.free_water_qc_path,
                    outputs=published_fw,
                )
            )

    if "microstructure_noddi" in run_targets:
        noddi_outputs = _microstructure_noddi_outputs(subject_root, config.subject_id, output_root)
        if 'microstructure_noddi' in parallel_tasks:
            tasks.append(parallel_tasks['microstructure_noddi'])
        elif config.resume and _microstructure_noddi_complete(subject_root, config.subject_id, output_root, config=config):
            published_noddi = _publish_microstructure_noddi_outputs(noddi_outputs, layout, config.subject_id)
            tasks.append(
                ProductTaskRecord(
                    name="microstructure.noddi",
                    status="skipped",
                    reason="completed NODDI outputs found",
                    manifest_path=noddi_outputs["manifest"],
                    qc_path=noddi_outputs["qc"],
                    outputs=published_noddi,
                )
            )
        elif not config.execute:
            tasks.append(ProductTaskRecord(name="microstructure.noddi", status="planned", reason="execute=False"))
        elif any(not path.is_file() for path in raw.values()):
            missing = [label for label, path in raw.items() if not path.is_file()]
            tasks.append(ProductTaskRecord(name="microstructure.noddi", status="blocked", reason="missing raw input: " + ", ".join(missing)))
        elif noddi_ineligible := _noddi_ineligible(_resolve_analysis_inputs(subject_root, config.subject_id, output_root)):  # LE-1
            tasks.append(ProductTaskRecord(name="microstructure.noddi", status="blocked", reason=noddi_ineligible))
        else:
            from microstructure import MicrostructureConfig, run_microstructure
            from shared.pipeline import ensure_native_dti_bundle, find_subject_root, resolve_preprocessed_input_bundle

            _emit("[Orchestrator] Running Microstructure NODDI", log)
            raw_bundle = find_subject_root(
                subject_root,
                config.subject_id,
                brain_mask_config=selected_mask_config,
                output_root=output_root,
            )
            analysis_input_bundle = resolve_preprocessed_input_bundle(raw_bundle, output_root=output_root)
            native_bundle = ensure_native_dti_bundle(
                analysis_input_bundle,
                fit_method=config.microstructure_fit_method,
                reuse=True,
                log=log,
            )
            result = run_microstructure(
                MicrostructureConfig(
                    subject_id=config.subject_id,
                    raw_input_bundle=analysis_input_bundle,
                    native_bundle=native_bundle,
                    output_dir=micro_stage_dir,
                    roi_label_map=parcellation,
                    # Free-water has its own preceding task. A fresh run must
                    # not fit it a second time while entering NODDI.
                    run_free_water=False,
                    run_noddi=True,
                    free_water_chunk_size=config.microstructure_free_water_chunk_size,
                    free_water_engine=config.microstructure_free_water_engine,
                    free_water_n_jobs=config.microstructure_free_water_n_jobs,
                    free_water_vox_per_chunk=config.microstructure_free_water_vox_per_chunk,
                    free_water_max_fraction_for_tissue=config.microstructure_free_water_max_fraction_for_tissue,
                    free_water_device=_stage_compute_device(config),
                    noddi_device=_stage_compute_device(config),
                    force_recompute=not config.resume,
                ),
                log=log,
            )
            published_noddi = _publish_microstructure_noddi_outputs(
                {
                    "noddi_ndi": result.noddi_ndi_path,
                    "noddi_odi": result.noddi_odi_path,
                    "noddi_fwf": result.noddi_fwf_path,
                    "noddi_tissue_valid_mask": result.noddi_tissue_valid_mask_path,
                    "noddi_rmse": result.noddi_rmse_path,
                    "noddi_nrmse": result.noddi_nrmse_path,
                    "noddi_qc": result.noddi_qc_path,
                },
                layout,
                config.subject_id,
            )
            tasks.append(
                ProductTaskRecord(
                    name="microstructure.noddi",
                    status="completed",
                    manifest_path=noddi_outputs["manifest"],
                    qc_path=result.noddi_qc_path,
                    outputs=published_noddi,
                )
            )

    if "microstructure_dki" in run_targets:
        from microstructure.dki import run_dki

        dki_plan = plan_by_target.get("microstructure_dki")
        if 'microstructure_dki' in parallel_tasks:
            tasks.append(parallel_tasks['microstructure_dki'])
        elif not config.execute:
            tasks.append(ProductTaskRecord(name="microstructure.dki", status="planned", reason="execute=False"))
        elif dki_plan and dki_plan.status == "blocked":
            tasks.append(ProductTaskRecord(name="microstructure.dki", status="blocked", reason=dki_plan.reason))
        else:
            _emit("[Orchestrator] Running guarded Microstructure DKI", log)
            # Resolve again after preprocessing: raw-gradient eligibility is not
            # permission to fit stale gradients or a mask from a different grid.
            try:
                result = run_dki(_dki_config(config, _resolve_analysis_inputs(subject_root, config.subject_id, output_root)), log=log)
                raw_dki = {key: path for key, path in result.outputs.items() if key not in {"manifest", "progress"}}
                raw_dki.update({f"mkcurve_{key}": path for key, path in result.mkcurve_outputs.items()})
                published_dki = _publish_microstructure_dki_outputs(raw_dki, layout, config.subject_id)
                tasks.append(ProductTaskRecord(
                    name="microstructure.dki", status="skipped" if result.status == "cached" else "completed",
                    reason="matching DKI outputs reused" if result.status == "cached" else "",
                    manifest_path=result.manifest_path, qc_path=result.qc_path, outputs=published_dki,
                ))
            except Exception as exc:
                tasks.append(ProductTaskRecord(name="microstructure.dki", status="failed", reason=stage_failure_text("microstructure_dki", exc, output_root)))  # LE-6
                _emit(f"[Orchestrator] DKI failed; other selected products can continue: {stage_failure_text('microstructure_dki', exc, output_root)}", log)

    if "microstructure_ifw" in run_targets:
        from microstructure.ifw import IfwBlocked, run_ifw

        ifw_plan = plan_by_target.get("microstructure_ifw")
        ifw_outputs = _microstructure_ifw_outputs(subject_root, config.subject_id, output_root)
        if not config.execute:
            tasks.append(ProductTaskRecord(name="microstructure.ifw", status="planned", reason="execute=False"))
        elif ifw_plan and ifw_plan.status == "blocked":
            tasks.append(ProductTaskRecord(name="microstructure.ifw", status="blocked", reason=ifw_plan.reason))
        else:
            _emit("[Orchestrator] Running Microstructure iFW", log)
            try:
                ifw_inputs = _resolve_analysis_inputs(subject_root, config.subject_id, output_root)
                result = run_ifw(_ifw_config(config, ifw_inputs, parcellation), log=lambda message: _emit(message, log))
                published_ifw = _publish_microstructure_ifw_outputs(
                    {
                        "ifw": result.ifw_path,
                        "fw_volume_fraction": result.fw_volume_fraction_path,
                        "roi_stats_csv": result.roi_stats_csv_path,
                    },
                    layout,
                    config.subject_id,
                )
                tasks.append(ProductTaskRecord(
                    name="microstructure.ifw", status="skipped" if result.status == "cached" else "completed",
                    reason=("matching iFW outputs reused; " if result.status == "cached" else "")
                    + f"TE {result.echo_time_ms:g} ms from {result.echo_time_source}",
                    manifest_path=result.record_path,
                    outputs=published_ifw,
                ))
            except IfwBlocked as exc:
                tasks.append(ProductTaskRecord(name="microstructure.ifw", status="blocked", reason=str(exc)))
                _emit(f"[Orchestrator] iFW stopped; other selected products can continue: {exc}", log)
            except Exception as exc:
                tasks.append(ProductTaskRecord(name="microstructure.ifw", status="failed", reason=stage_failure_text("microstructure_ifw", exc, output_root)))  # LE-6
                _emit(f"[Orchestrator] iFW failed; other selected products can continue: {stage_failure_text('microstructure_ifw', exc, output_root)}", log)

    if "tractography" in run_targets and primary_tractography_backend == 'ukf':
        from tractography.ukf import run_ukf
        try:
            if not config.execute:
                tasks.append(ProductTaskRecord(name='tractography.ukf', status='planned', reason='execute=False'))
            else:
                result = run_ukf(_ukf_raw(config, analysis_inputs), ukf_dir,
                    options=config.ukf_parameters, executable=config.ukf_executable,
                    device=getattr(config, "ddseg_device", "auto") or getattr(config, "surface_device", "auto") or "auto",
                    force=not config.resume, log=log)
                published_ukf = _publish_tractography_outputs("ukf", ukf_outputs, layout, config.subject_id)
                tasks.append(ProductTaskRecord(name='tractography.ukf',
                    status='skipped' if result['status'] == 'cached' else 'completed',
                    qc_path=ukf_outputs['qc'], manifest_path=ukf_outputs['manifest'],
                    outputs={key: value for key, value in published_ukf.items() if key not in {'qc', 'manifest'}}))
        except Exception as exc:
            tasks.append(ProductTaskRecord(name='tractography.ukf', status='failed', reason=stage_failure_text('tractography', exc, output_root),  # LE-6
                qc_path=ukf_outputs['qc'] if ukf_outputs['qc'].is_file() else None,
                manifest_path=ukf_outputs['manifest'] if ukf_outputs['manifest'].is_file() else None))
            _emit('[Orchestrator] UKF failed; downstream UKF consumers blocked: ' + stage_failure_text('tractography', exc, output_root), log)

    ukf_upstream_invalid = (primary_tractography_backend == 'ukf' and config.execute and
        (any(task.name == 'tractography.ukf' and task.status not in {'completed', 'skipped'} for task in tasks)
         or not _ukf_current(config, analysis_inputs, ukf_dir)))

    if "tractography" in run_targets and primary_tractography_backend != 'ukf':
        tractography_qc = csd_qc if primary_tractography_backend == "csd_act" else dti_qc
        tractography_manifest = csd_dir / "csd_act_manifest.json" if primary_tractography_backend == "csd_act" else dti_manifest
        tractography_task_name = "tractography.csd_act" if primary_tractography_backend == "csd_act" else "tractography.dti_det"
        tractography_complete = (
            _csd_act_complete(
                csd_qc,
                csd_dir / "csd_act_manifest.json",
                csd_tractogram,
                csd_tractogram_trk,
                csd_tractogram_vtk,
                sift2_weights,
                analysis_inputs,
                allow_ddseg_only=config.allow_act_ddseg_only,
                use_sift2=bool(csd_opts["use_sift2"]),
            )
            and (not (config.bundle_tractography_backend or config.csd_act_parameters)
                 or _csd_bundle_parameters_current(config, csd_dir / 'csd_act_manifest.json'))
            if primary_tractography_backend == "csd_act"
            else _qc_completed(tractography_qc) and tractogram_trk.is_file()
            and _dti_tracking_frame_current(dti_manifest, analysis_inputs)
            and (not (config.bundle_tractography_backend or config.dti_parameters)
                 or (_dti_bundle_source_current(config, dti_manifest, analysis_inputs)
                     and _dti_bundle_qc_acceptable(config, dti_qc, tractogram_trk)))
        )
        if config.resume and tractography_complete:
            published_tract = _publish_tractography_outputs(
                primary_tractography_backend,
                {
                    "tractogram": tractogram,
                    "tractogram_trk": tractogram_trk,
                    "tractogram_vtk": current_vtk if primary_tractography_backend == 'csd_act' or current_vtk.is_file() else None,
                    "sift2_weights": (
                        sift2_weights
                        if primary_tractography_backend == "csd_act"
                        and _sift2_weights_current(
                            sift2_weights,
                            csd_tractogram,
                            csd_dir / "csd_act_manifest.json",
                            csd_qc,
                            use_sift2=bool(csd_opts["use_sift2"]),
                        )
                        else None
                    ),
                },
                layout,
                config.subject_id,
            )
            tasks.append(
                ProductTaskRecord(
                    name=tractography_task_name,
                    status="skipped",
                    reason="completed outputs found",
                    qc_path=tractography_qc,
                    manifest_path=tractography_manifest,
                    outputs=published_tract,
                )
            )
        elif not config.execute:
            tasks.append(ProductTaskRecord(name=tractography_task_name, status="planned", reason="execute=False"))
        elif any(not path.is_file() for path in raw.values()):
            missing = [label for label, path in raw.items() if not path.is_file()]
            tasks.append(ProductTaskRecord(name=tractography_task_name, status="blocked", reason="missing raw input: " + ", ".join(missing)))
        elif primary_tractography_backend == "csd_act" and segmentation is None:
            tasks.append(ProductTaskRecord(name=tractography_task_name, status="blocked", reason="missing DDSeg segmentation"))
        elif primary_tractography_backend == "csd_act" and parcellation is None and not config.allow_act_ddseg_only:
            tasks.append(ProductTaskRecord(name=tractography_task_name, status="blocked", reason="missing DDParcel anatomical labels for ACT"))
        elif primary_tractography_backend == "csd_act" and ddseg_world_qc_gate() is not None:
            tasks.append(
                ProductTaskRecord(
                    name=tractography_task_name,
                    status="blocked",
                    reason="DDSeg world-space QC gate failed: " + str(ddseg_world_qc_state["failure"]),
                )
            )
        else:
            if primary_tractography_backend == "csd_act":
                from tractography.act_prep import ACTPrepConfig, run_act_prep
                from tractography.csd import CSDActConfig, run_csd_act

                _emit(f"[Orchestrator] Running CSD/ACT {run_name}", log)
                task_started = _start_task_timer(f"CSD/ACT {run_name}", log)
                anatomy_sources = {
                    "ddseg_source_dwi": _recorded_source_dwi(layout.anatomy_input_dir("ddseg") / "ddseg_qc.json", "source_dwi"),
                    "ddparcel_source_dwi": _recorded_source_dwi(layout.anatomy_input_dir("ddparcel") / "ddparcel_source.json", "dwi"),
                    "csd_dwi": analysis_inputs["dwi"].resolve().as_posix(),
                }
                if parcellation is None:
                    _emit("[Orchestrator] WARNING: Explicit DDSeg-only ACT fallback; subcortical GM priors are unavailable.", log)
                act_prep = run_act_prep(
                    ACTPrepConfig(
                        subject_id=config.subject_id,
                        segmentation_path=segmentation,
                        output_dir=layout.act_prep,
                        execute=True,
                        parcellation_path=parcellation,
                        mrtrix_bin_dir=config.mrtrix_bin_dir,
                        anatomy_source=anatomy_sources,
                        allow_ddseg_only=config.allow_act_ddseg_only,
                    ),
                    log=log,
                )
                result = run_csd_act(
                    CSDActConfig(
                        subject_id=config.subject_id,
                        dwi_path=analysis_inputs["dwi"],
                        bval_path=analysis_inputs["bval"],
                        bvec_path=analysis_inputs["bvec"],
                        mask_path=analysis_inputs["mask"],
                        five_tt_path=act_prep.five_tt_path,
                        gmwmi_path=act_prep.gmwmi_path,
                        output_dir=csd_dir,
                        tractogram_dir=tractogram_dir,
                        algorithm=csd_opts["algorithm"],
                        select_streamlines=csd_opts["select_streamlines"],
                        min_length_mm=csd_opts["min_length_mm"],
                        max_length_mm=csd_opts["max_length_mm"],
                        step_size_mm=csd_opts["step_size_mm"],
                        cutoff=csd_opts["cutoff"],
                        use_sift2=csd_opts["use_sift2"],
                        export_trk=True,
                        export_vtk=True,
                        mrtrix_bin_dir=config.mrtrix_bin_dir,
                        nthreads=config.mrtrix_nthreads,
                        random_seed=csd_opts["random_seed"],
                        seeding=csd_opts["seeding"],
                        anatomy_source_dwi=_anatomy_dwi_for_check(anatomy_sources),
                        allow_anatomy_space_mismatch=config.allow_anatomy_space_mismatch,
                        act_prep_qc_path=act_prep.qc_path,
                        execute=True,
                    ),
                    log=log,
                )
                _finish_task_timer(f"CSD/ACT {run_name}", task_started, log)
                published_csd = _publish_tractography_outputs(
                    "csd_act",
                    {
                        "tractogram": result.tractogram_path,
                        "tractogram_trk": result.tractogram_trk_path,
                        "tractogram_vtk": result.tractogram_vtk_path,
                        "sift2_weights": result.sift2_weights_path,
                    },
                    layout,
                    config.subject_id,
                )
                tasks.append(
                    ProductTaskRecord(
                        name=tractography_task_name,
                        status="completed",
                        manifest_path=result.manifest_path,
                        qc_path=result.qc_path,
                        outputs=published_csd,
                    )
                )
            else:
                from tractography.dti import DTITrackingConfig, run_dti_tracking
                from shared.pipeline import RawInputBundle

                dti_opts = _effective_dti_tracking_options(config)
                _emit(f"[Orchestrator] Running DTI tractography {run_name}", log)
                task_started = _start_task_timer(f"DTI tractography {run_name}", log)
                result = run_dti_tracking(
                    DTITrackingConfig(
                        subject_id=config.subject_id,
                        input_root=subject_root,
                        input_bundle=RawInputBundle(
                            subject_root=subject_root,
                            subject_id=config.subject_id,
                            input_dir=analysis_inputs["dwi"].parent,
                            dwi_path=analysis_inputs["dwi"],
                            bval_path=analysis_inputs["bval"],
                            bvec_path=analysis_inputs["bvec"],
                            mask_path=analysis_inputs["mask"],
                        ),
                        output_dir=dti_tractogram_dir,
                        fit_method=dti_opts["fit_method"],
                        tracking_method="deterministic",
                        output_format="trk",
                        step_size_mm=dti_opts["step_size_mm"],
                        max_angle_deg=dti_opts["max_angle_deg"],
                        seed_density=dti_opts["seed_density"],
                        # DTI produces at most one seed per selected voxel at
                        # the default density.  Honor the unified CLI's
                        # streamline budget so whole-brain runs do not seed
                        # every eligible voxel and exhaust memory on Windows.
                        max_seed_voxels=config.select_streamlines,
                        random_seed=dti_opts["random_seed"],
                        min_fa=dti_opts["min_fa"],
                        min_length_mm=dti_opts["min_length_mm"],
                        max_length_mm=dti_opts["max_length_mm"],
                        device=_stage_compute_device(config),
                        execute=True,
                    ),
                    log=log,
                )
                _finish_task_timer(f"DTI tractography {run_name}", task_started, log)
                published_dti_tr = _publish_tractography_outputs(
                    "dti_det",
                    {"tractogram_trk": result.streamlines_path},
                    layout,
                    config.subject_id,
                )
                tasks.append(
                    ProductTaskRecord(
                        name=tractography_task_name,
                        status="completed",
                        manifest_path=result.manifest_path,
                        qc_path=result.qc_path,
                        outputs=published_dti_tr,
                    )
                )

    bundle_source_invalid = False
    if config.execute and config.bundle_tractography_backend:
        tracking_tasks = [task for task in tasks if task.name == 'tractography.' + primary_tractography_backend]
        bundle_source_invalid = not tracking_tasks or tracking_tasks[-1].status not in {'completed', 'skipped'}
        if primary_tractography_backend == 'ukf':
            bundle_source_invalid = bundle_source_invalid or ukf_upstream_invalid
        elif primary_tractography_backend == 'dti_det':
            bundle_source_invalid = bundle_source_invalid or not (_dti_bundle_qc_acceptable(config, dti_qc, tractogram_trk)
                                                                  and _dti_bundle_source_current(config, dti_manifest, analysis_inputs))
        else:
            bundle_source_invalid = bundle_source_invalid or not _csd_act_complete(
                csd_qc, csd_dir / 'csd_act_manifest.json', csd_tractogram,
                csd_tractogram_trk, csd_tractogram_vtk, sift2_weights, analysis_inputs,
                allow_ddseg_only=config.allow_act_ddseg_only,
                use_sift2=bool(csd_opts["use_sift2"]))
            bundle_source_invalid = bundle_source_invalid or not _csd_bundle_parameters_current(config, csd_dir / 'csd_act_manifest.json')

    # Batch 2 item 5: each tracking variant publishes its bundles into its own subfolder.
    bundle_publish_backend = _bundle_publish_backend(config)
    tractcloud_publish_source = (SUPPLIED_BUNDLE_SOURCE if config.tractcloud_input_tractography is not None
                                 else bundle_publish_backend)

    def wma_publish_source() -> str:
        """``supplied`` unless WMA reads this run's own tractogram (a user file or a discovered older file)."""

        if config.wma_input_tractography is not None:
            return SUPPLIED_BUNDLE_SOURCE
        if wma_input_tractography is None or any(_same_file_path(wma_input_tractography, own)
                                                 for own in (tractogram, current_vtk)):
            return bundle_publish_backend
        return SUPPLIED_BUNDLE_SOURCE

    if "bundles" in run_targets:
        wmql_qc = wmql_dir / "wmql_qc.json"
        if bundle_source_invalid:
            tasks.append(ProductTaskRecord(name='bundles.wmql', status='blocked', reason='selected tractography did not pass current-run QC'))
        elif ukf_upstream_invalid:
            tasks.append(ProductTaskRecord(name='bundles.wmql', status='blocked', reason='current UKF run is not QC-valid'))
        elif config.resume and _wmql_complete(
            wmql_qc,
            query_preset=config.wmql_query_preset,
            query_selection=config.wmql_query_selection,
            atlas_mode=config.wmql_atlas_mode,
            input_tractography=tractogram_trk,
            parcellation=parcellation,
        ):
            published_wmql = _publish_bundles_outputs("wmql", wmql_dir, layout, source=bundle_publish_backend)
            tasks.append(ProductTaskRecord(name="bundles.wmql", status="skipped", reason="completed outputs found", qc_path=wmql_qc, manifest_path=wmql_dir / "wmql_manifest.json", outputs=published_wmql))
        elif not config.execute:
            tasks.append(ProductTaskRecord(name="bundles.wmql", status="planned", reason="execute=False"))
        elif parcellation is None:
            tasks.append(ProductTaskRecord(name="bundles.wmql", status="blocked", reason="missing parcellation"))
        elif not tractogram_trk.is_file():
            tasks.append(ProductTaskRecord(name="bundles.wmql", status="blocked", reason="missing TRK tractogram"))
        else:
            from tractography.wmql import WMQLConfig, run_wmql_bundle_segmentation

            _emit(f"[Orchestrator] Running WMQL bundles {run_name}", log)
            task_started = _start_task_timer(f"WMQL bundles {run_name}", log)
            result = run_wmql_bundle_segmentation(
                WMQLConfig(
                    subject_id=config.subject_id,
                    input_tractography=tractogram_trk,
                    atlas_path=parcellation,
                    output_dir=wmql_dir,
                    tract_querier_root=config.tract_querier_root,
                    python_executable=config.wmql_python_executable,
                    query_preset=config.wmql_query_preset,
                    query_selection=config.wmql_query_selection,
                    atlas_mode=config.wmql_atlas_mode,
                    execute=True,
                ),
                log=log,
            )
            _finish_task_timer(f"WMQL bundles {run_name}", task_started, log)
            wmql_complete = _wmql_complete(
                result.qc_path,
                manifest_path=result.manifest_path,
                input_tractography=tractogram_trk,
                parcellation=parcellation,
                query_preset=config.wmql_query_preset,
                query_selection=config.wmql_query_selection,
                atlas_mode=config.wmql_atlas_mode,
            )
            wmql_rec = _task_from_result(
                "bundles.wmql",
                result,
                status="completed" if wmql_complete else "failed",
                reason="" if wmql_complete else _read_json(result.qc_path).get('error', "WMQL scientific QC failed"),
            )
            if wmql_complete:
                wmql_rec = replace(wmql_rec, outputs=_publish_bundles_outputs("wmql", wmql_dir, layout, wmql_rec.outputs,
                                                                           source=bundle_publish_backend))
            tasks.append(wmql_rec)

    if "saf" in run_targets:
        saf_qc = saf_dir / "saf_qc.json"
        fod_candidate = csd_dir / f"{config.subject_id}_wmfod_norm.mif"
        fod_path = fod_candidate if fod_candidate.is_file() else (csd_dir / f"{config.subject_id}_wmfod.mif")
        fs_dir = _resolve_optional_path(config.saf_fs_dir) or _surface_postprocess_saf_fs_dir(subject_root, config.subject_id, output_root)
        if config.resume and _saf_complete(saf_dir, fod_path=fod_path, fs_dir=fs_dir, config=config):
            saf_qc_data = _read_json(saf_qc)
            saf_vtk = saf_dir / "SAF.vtk"
            streamline_count = saf_qc_data.get("streamline_count")
            published_saf = _publish_tractography_outputs(
                "saf",
                {
                    "tractogram": saf_tractogram,
                    "tractogram_vtk": saf_vtk if saf_vtk.is_file() else None,
                    "streamline_count": str(streamline_count) if streamline_count is not None else None,
                },
                layout,
                config.subject_id,
            )
            tasks.append(
                ProductTaskRecord(
                    name="tractography.saf",
                    status="skipped",
                    reason="completed outputs found",
                    qc_path=saf_qc,
                    manifest_path=saf_dir / "saf_manifest.json",
                    outputs=published_saf,
                )
            )
        elif not config.execute:
            tasks.append(ProductTaskRecord(name="tractography.saf", status="planned", reason="execute=False"))
        else:
            pregenerated_tractogram = _resolve_optional_path(config.saf_pregenerated_tractogram)
            saf_tckgen_options = config.saf_tckgen_options
            saf_opts = _effective_saf_options(config)
            saf_maxlen = saf_opts["maxlen"]
            saf_select = saf_opts["select_streamlines"]
            if pregenerated_tractogram is None:
                preproc_outputs = _preprocessing_outputs(subject_root, config.subject_id, output_root)
                seed_mask = preproc_outputs["mask"] if preproc_outputs["mask"].is_file() else raw["mask"]
                if not seed_mask.is_file():
                    tasks.append(
                        ProductTaskRecord(
                            name="tractography.saf",
                            status="blocked",
                            reason="missing pregenerated tractogram and no brain mask available for SAF tckgen",
                        )
                    )
                    seed_mask = None
                elif not saf_tckgen_options.strip():
                    saf_tckgen_options = (
                        f"-seed_image {seed_mask.expanduser().resolve().as_posix()} "
                        f"-cutoff 0.05 -select {saf_select} -maxlength {saf_maxlen:g}"
                    )
            if fs_dir is None:
                tasks.append(
                    ProductTaskRecord(
                        name="tractography.saf",
                        status="blocked",
                        reason="missing --saf-fs-dir or completed whole DDSurfer postprocess outputs",
                    )
                )
            elif not fod_path.is_file():
                tasks.append(ProductTaskRecord(name="tractography.saf", status="blocked", reason="missing CSD FOD output for SAF"))
            elif pregenerated_tractogram is None and 'seed_mask' in locals() and seed_mask is None:
                pass
            else:
                from tractography import SAFConfig, run_saf

                _emit(f"[Orchestrator] Running SAF {run_name}", log)
                result = run_saf(
                    SAFConfig(
                        subject_id=config.subject_id,
                        input_root=subject_root,
                        fs_dir=fs_dir,
                        fod_path=fod_path,
                        output_dir=saf_dir,
                        pregenerated_tractogram=pregenerated_tractogram,
                        tckgen_options=saf_tckgen_options,
                        mrtrix_bin_dir=config.mrtrix_bin_dir,
                        mrtrix_prefix=config.saf_mrtrix_prefix,
                        notrunc=saf_opts["notrunc"],
                        fast_intersection=saf_opts["fast_intersection"],
                        gwg_hard=saf_opts["gwg_hard"],
                        pialfilter=saf_opts["pialfilter"],
                        maxlen=saf_maxlen,
                        random_seed=saf_opts["random_seed"],
                        force_recompute=not config.resume,
                        execute=True,
                    ),
                    log=log,
                )
                published_saf = _publish_tractography_outputs(
                    "saf",
                    {
                        "tractogram": result.saf_tractogram,
                        "tractogram_vtk": result.saf_vtk_path,
                        "streamline_count": str(result.streamline_count) if result.streamline_count is not None else None,
                    },
                    layout,
                    config.subject_id,
                )
                tasks.append(
                    ProductTaskRecord(
                        name="tractography.saf",
                        status="completed",
                        qc_path=result.qc_path,
                        manifest_path=result.manifest_path,
                        outputs=published_saf,
                    )
                )

    bundle_conversion_error = None
    if (config.execute and config.bundle_tractography_backend == 'dti_det'
            and set(run_targets).intersection({'wma', 'tractcloud'}) and not bundle_source_invalid):
        from tractography.conversion import ensure_vtk_tractogram
        try:
            ensure_vtk_tractogram(tractogram_trk, current_vtk)
            _publish_dti_vtk_to_task(tasks, current_vtk, layout, config.subject_id)
        except (OSError, ValueError, RuntimeError) as exc:
            bundle_conversion_error = 'Automatic DTI-to-VTK conversion failed: ' + str(exc)

    wma_source_error = None
    if config.execute and wma_on_selected_source and "wma" in run_targets and not config.bundle_tractography_backend:
        # Batch 2 item 5: WMA on the chosen CSD/ACT or DTI tractogram of this run; never an older tractogram.
        tracking_tasks = [task for task in tasks if task.name == 'tractography.' + primary_tractography_backend]
        if tracking_tasks and tracking_tasks[-1].status not in {'completed', 'skipped'}:
            wma_source_error = 'selected tractography did not pass current-run QC'
        elif primary_tractography_backend == 'dti_det':
            if not _qc_completed(dti_qc) or not tractogram_trk.is_file():
                wma_source_error = 'Current DTI tractography is not QC-valid; no historical CSD fallback'
            else:
                from tractography.conversion import ensure_vtk_tractogram
                try:
                    ensure_vtk_tractogram(tractogram_trk, current_vtk)
                    _publish_dti_vtk_to_task(tasks, current_vtk, layout, config.subject_id)
                except (OSError, ValueError, RuntimeError) as exc:
                    wma_source_error = 'Automatic DTI-to-VTK conversion failed: ' + str(exc)

    if "wma" in run_targets:
        wma_qc = wma_dir / "wma_org_atlas_qc.json"
        wma_summary = _wma_output_summary(wma_dir)
        anatomical_tract_count = int(wma_summary.get("anatomical_tract_count", 0) or 0)
        nonempty_tract_count = int(wma_summary.get("anatomical_tract_nonempty_count", 0) or 0)
        wma_resume_complete = bool(config.resume and _wma_complete(
            wma_dir,
            input_tractography=wma_input_tractography,
            atlas_dir=config.wma_atlas_dir,
            atlas_family=config.wma_atlas,
            wma_root=config.wma_root,
            export_diffusion_measures=config.wma_export_diffusion_measures,
        ))
        if bundle_source_invalid or bundle_conversion_error or wma_source_error:
            tasks.append(ProductTaskRecord(name='bundles.wma', status='blocked', reason=bundle_conversion_error or wma_source_error or 'selected tractography did not pass current-run QC'))
        elif (ukf_upstream_invalid and config.wma_input_tractography is None
                and not ('tractography' in input_blocked_targets and wma_resume_complete)):
            # F1: the block is lifted only when the input gate stopped tractography (the UKF
            # prerequisite did not run) and the WMA result is complete on resume. A UKF failure
            # or a stale UKF output keeps WMA blocked, so a WMA result made from an older
            # tractogram is not reported as skipped.
            tasks.append(ProductTaskRecord(name='bundles.wma', status='blocked', reason='current UKF run is not QC-valid'))
        elif wma_resume_complete:
            published_wma = _publish_bundles_outputs(
                "wma",
                wma_dir,
                layout,
                {
                    "anatomical_tract_count": str(anatomical_tract_count),
                    "anatomical_tract_nonempty_count": str(nonempty_tract_count),
                },
                source=wma_publish_source(),
            )
            tasks.append(
                ProductTaskRecord(
                    name="bundles.wma",
                    status="skipped",
                    reason="completed outputs found",
                    qc_path=wma_qc,
                    manifest_path=wma_dir / "wma_org_atlas_manifest.json",
                    outputs=published_wma,
                )
            )
        elif not config.execute:
            reason = "execute=False"
            if config.resume and _qc_completed(wma_qc):
                reason = "execute=False; existing QC present but anatomical tracts missing"
            tasks.append(ProductTaskRecord(name="bundles.wma", status="planned", reason=reason))
        else:
            if config.wma_input_tractography is not None:
                wma_input_tractography = _resolve_wma_input_tractography(
                    subject_root,
                    config.wma_input_tractography,
                    output_root=output_root,
                )
            elif primary_tractography_backend != 'ukf' and not config.bundle_tractography_backend and not wma_on_selected_source:
                wma_input_tractography = _resolve_wma_input_tractography(
                    subject_root,
                    None,
                    output_root=output_root,
                )
            if config.resume and _wma_complete(
                wma_dir,
                input_tractography=wma_input_tractography,
                atlas_dir=config.wma_atlas_dir,
                atlas_family=config.wma_atlas,
                wma_root=config.wma_root,
                export_diffusion_measures=config.wma_export_diffusion_measures,
            ):
                published_wma = _publish_bundles_outputs(
                    "wma",
                    wma_dir,
                    layout,
                    {"anatomical_tract_count": str(anatomical_tract_count), "anatomical_tract_nonempty_count": str(nonempty_tract_count)},
                    source=wma_publish_source(),
                )
                tasks.append(ProductTaskRecord(name="bundles.wma", status="skipped", reason="completed outputs found", qc_path=wma_qc, manifest_path=wma_dir / "wma_org_atlas_manifest.json", outputs=published_wma))
            elif wma_input_tractography is None:
                tasks.append(
                    ProductTaskRecord(
                        name="bundles.wma",
                        status="blocked",
                        reason="Select --tractography-backend ukf for automatic UKF-to-WMA tracking, or optionally provide --wma-input-tractography; no silent CSD substitution",
                    )
                )
            elif not wma_input_tractography.is_file():
                tasks.append(ProductTaskRecord(name='bundles.wma', status='blocked', reason='selected tractography file is missing'))
            elif (
                wma_input_tractography.suffix.lower() == ".tck"
                and _resolve_mrtrix_command("tckconvert", config.mrtrix_bin_dir) is None
            ):
                tasks.append(
                    ProductTaskRecord(
                        name="bundles.wma",
                        status="blocked",
                        reason="TCK input requires MRtrix3 tckconvert",
                    )
                )
            elif config.wma_atlas_dir is None:
                tasks.append(ProductTaskRecord(name="bundles.wma", status="blocked", reason="missing --wma-atlas-dir"))
            else:
                from tractography import WMAOrgAtlasConfig, run_wma_org_atlas

                _emit(f"[Orchestrator] Running WMA {run_name}", log)
                result = run_wma_org_atlas(
                    WMAOrgAtlasConfig(
                        subject_id=config.subject_id,
                        input_tractography=wma_input_tractography,
                        atlas_dir=config.wma_atlas_dir,
                        atlas_family=config.wma_atlas,
                        output_dir=wma_dir,
                        wma_root=config.wma_root,
                        num_threads=config.wma_num_threads,
                        mrtrix_bin_dir=config.mrtrix_bin_dir,
                        use_virtual_x=config.wma_use_virtual_x,
                        export_diffusion_measures=config.wma_export_diffusion_measures,
                        fiber_tract_measurements_cli=config.fiber_tract_measurements_cli,
                        device=_stage_compute_device(config),
                        execute=True,
                    ),
                    log=log,
                )
                wma_complete = _wma_complete(
                    wma_dir,
                    input_tractography=wma_input_tractography,
                    atlas_dir=config.wma_atlas_dir,
                    atlas_family=config.wma_atlas,
                    wma_root=config.wma_root,
                    export_diffusion_measures=config.wma_export_diffusion_measures,
                )
                wma_rec = _task_from_result(
                    "bundles.wma",
                    result,
                    status="completed" if wma_complete else "failed",
                    reason="" if wma_complete else "WMA outputs did not satisfy the anatomical-tract QC contract",
                )
                if wma_complete:
                    wma_rec = replace(wma_rec, outputs=_publish_bundles_outputs("wma", wma_dir, layout, wma_rec.outputs,
                                                                             source=wma_publish_source()))
                tasks.append(wma_rec)

    if "tractcloud" in run_targets:
        tractcloud_qc = tractcloud_dir / "tractcloud_qc.json"
        conversion_error = bundle_conversion_error
        if (config.execute and primary_tractography_backend == 'dti_det'
                and config.tractcloud_input_tractography is None and not config.bundle_tractography_backend):
            if (not _qc_completed(dti_qc) or not tractogram_trk.is_file()
                    or not _dti_tracking_frame_current(dti_manifest, analysis_inputs)):
                conversion_error = 'Current DTI tractography is not QC-valid; no historical CSD fallback'
            else:
                from tractography.conversion import ensure_vtk_tractogram
                try:
                    ensure_vtk_tractogram(tractogram_trk, current_vtk)
                    _publish_dti_vtk_to_task(tasks, current_vtk, layout, config.subject_id)
                except (OSError, ValueError, RuntimeError) as exc:
                    conversion_error = 'Automatic DTI-to-VTK conversion failed: ' + str(exc)
        tractcloud_input_tractography = _resolve_bundle_input_tractography(
            subject_root,
            config.tractcloud_input_tractography,
            output_root=output_root,
            run_name=run_name,
            current_run_tractography=current_vtk,
            require_current_run=True,
        )
        if bundle_source_invalid:
            tasks.append(ProductTaskRecord(name='bundles.tractcloud', status='blocked', reason='selected tractography did not pass current-run QC'))
        elif conversion_error:
            tasks.append(ProductTaskRecord(name='bundles.tractcloud', status='blocked', reason=conversion_error))
        elif ukf_upstream_invalid and config.tractcloud_input_tractography is None:
            tasks.append(ProductTaskRecord(name='bundles.tractcloud', status='blocked', reason='current UKF run is not QC-valid'))
        elif config.resume and _tractcloud_complete(
            tractcloud_dir,
            input_tractography=tractcloud_input_tractography,
            random_seed=config.tractcloud_random_seed,
            config=config,
        ):
            from tractography.tractcloud import summarize_tractcloud_outputs

            output_summary = summarize_tractcloud_outputs(tractcloud_dir)
            published_tc = _publish_bundles_outputs(
                "tractcloud",
                tractcloud_dir,
                layout,
                {"bundle_count": str(output_summary.get("bundle_count"))},
                source=tractcloud_publish_source,
            )
            tasks.append(
                ProductTaskRecord(
                    name="bundles.tractcloud",
                    status="skipped",
                    reason="completed outputs found",
                    qc_path=tractcloud_qc,
                    manifest_path=tractcloud_dir / "tractcloud_manifest.json",
                    outputs=published_tc,
                )
            )
        elif not config.execute:
            reason = "execute=False"
            if config.resume and _qc_completed(tractcloud_qc):
                reason = "execute=False; existing QC present but no bundle outputs found"
            tasks.append(ProductTaskRecord(name="bundles.tractcloud", status="planned", reason=reason))
        else:
            if tractcloud_input_tractography is None:
                tasks.append(ProductTaskRecord(name="bundles.tractcloud", status="blocked", reason="missing whole-brain VTK/VTP tractography for TractCloud"))
            else:
                from tractography import TractCloudConfig, run_tractcloud_parcellation

                _emit(f"[Orchestrator] Running TractCloud {run_name}", log)
                result = run_tractcloud_parcellation(
                    TractCloudConfig(
                        subject_id=config.subject_id,
                        input_tractography=tractcloud_input_tractography,
                        output_dir=tractcloud_dir,
                        tractcloud_root=config.tractcloud_root,
                        python_executable=config.tractcloud_python_executable,
                        data_dir=config.tractcloud_data_dir,
                        model_assets_dir=config.model_assets_dir,
                        device=tractcloud_device,
                        batch_size=config.tractcloud_batch_size,
                        random_seed=config.tractcloud_random_seed,
                        execute=True,
                    ),
                    log=log,
                )
                tc_rec = _task_from_result("bundles.tractcloud", result)
                if tc_rec.status in {"completed", "skipped"}:
                    tc_rec = replace(tc_rec, outputs=_publish_bundles_outputs("tractcloud", tractcloud_dir, layout, tc_rec.outputs,
                                                                               source=tractcloud_publish_source))
                tasks.append(tc_rec)

    if "connectome" in run_targets:
        # Batch 2: each tracking variant publishes into outputs/05_connectome/<source>/ (the bundle folder id; a SAF
        # child keeps "saf"), also with one tracking, so a later variant no longer replaces an earlier variant's files.
        connectome_publish_source = bundle_publish_backend
        run_fiber_count, run_sift2 = _resolved_connectome_flags(config, primary_tractography_backend)
        explicit_connectome_metrics = config.connectome_metrics is not None and bool(str(config.connectome_metrics).strip())
        if explicit_connectome_metrics and primary_tractography_backend != "csd_act":
            from shared.algorithm_selection import CONNECTOME, algorithms
            chosen_metrics = algorithms(config.connectome_metrics, CONNECTOME, "sift2")
            if "sift2" in chosen_metrics and "fiber_count" not in chosen_metrics:
                _emit(
                    f"[Orchestrator] SIFT2 connectome requires CSD/ACT weights; computing fiber-count connectome for {primary_tractography_backend}.",
                    log,
                )
        weighted_connectome_handled = False
        sift2_invalid_reason = (
            _sift2_weights_invalid_reason(
                sift2_weights,
                csd_tractogram,
                csd_dir / "csd_act_manifest.json",
                csd_qc,
                use_sift2=bool(csd_opts["use_sift2"]),
            )
            if primary_tractography_backend == "csd_act"
            else "SIFT2 requires CSD/ACT tractography"
        )
        sift2_weights_valid = primary_tractography_backend == "csd_act" and sift2_invalid_reason is None
        if (
            run_sift2
            and primary_tractography_backend == "csd_act"
            and not sift2_weights_valid
            and sift2_weights.is_file()
        ):
            _emit(
                f"[Orchestrator] Refusing unverified SIFT2 weights ({sift2_invalid_reason}): {sift2_weights}",
                log,
            )
        if run_fiber_count:
            conn_qc = connectome_dir / f"{config.subject_id}-connectome-streamline_count_qc.json"
            conn_matrix = connectome_dir / f"{config.subject_id}-connectome-streamline_count.csv"
            conn_nodes = connectome_dir / f"{config.subject_id}-connectome-nodes.tsv"
            conn_manifest = connectome_dir / f"{config.subject_id}-connectome-streamline_count_manifest.json"
            if ukf_upstream_invalid:
                tasks.append(ProductTaskRecord(name='connectome.streamline_count', status='blocked', reason='current UKF run is not QC-valid'))
            elif config.resume and _connectome_complete(
                conn_qc,
                conn_matrix,
                conn_nodes,
                manifest_path=conn_manifest,
                tractography=tractogram,
                parcellation=parcellation,
                backend=config.connectome_backend,
                compress_mrtrix_dense=config.connectome_compress_mrtrix_dense,
            ):
                published_conn = _publish_connectome_outputs(
                    "streamline_count",
                    {
                        "matrix_path": conn_matrix,
                        "nodes_path": conn_nodes,
                        "node_parcellation_path": connectome_dir / f"{config.subject_id}-connectome-node-parcellation.nii.gz",
                    },
                    layout,
                    config.subject_id,
                    source=connectome_publish_source,
                )
                tasks.append(ProductTaskRecord(
                    name="connectome.streamline_count", status="skipped", reason="completed outputs found",
                    qc_path=conn_qc, manifest_path=conn_manifest,
                    outputs=published_conn,
                ))
            elif not config.execute:
                tasks.append(ProductTaskRecord(name="connectome.streamline_count", status="planned", reason="execute=False"))
            elif parcellation is None:
                tasks.append(ProductTaskRecord(name="connectome.streamline_count", status="blocked", reason="missing parcellation"))
            elif primary_tractography_backend == "csd_act" and not tractogram.is_file():
                tasks.append(ProductTaskRecord(name="connectome.streamline_count", status="blocked", reason="missing TCK tractogram"))
            elif primary_tractography_backend != "csd_act" and config.connectome_backend == "mrtrix":
                tasks.append(ProductTaskRecord(name="connectome.streamline_count", status="blocked", reason="UKF/DTI tractography currently supports python connectome backend only"))
            elif not tractogram.is_file():
                tasks.append(ProductTaskRecord(name="connectome.streamline_count", status="blocked", reason="missing tractogram"))
            else:
                from connectome import ConnectomeConfig, run_connectome

                _emit(f"[Orchestrator] Running connectome {run_name}", log)
                task_started = _start_task_timer(f"connectome {run_name}", log)
                result = run_connectome(
                    ConnectomeConfig(
                        subject_id=config.subject_id,
                        tractography_path=tractogram,
                        parcellation_path=parcellation,
                        output_dir=connectome_dir,
                        metric="streamline_count",
                        backend=config.connectome_backend,
                        mrtrix_bin_dir=config.mrtrix_bin_dir,
                        compress_mrtrix_dense=config.connectome_compress_mrtrix_dense,
                        execute=True,
                    ),
                    log=log,
                )
                _finish_task_timer(f"connectome {run_name}", task_started, log)
                conn_rec = _task_from_result("connectome.streamline_count", result)
                if conn_rec.status in {"completed", "skipped"}:
                    conn_raw_outputs = dict(conn_rec.outputs)
                    conn_raw_outputs.setdefault(
                        "node_parcellation_path",
                        connectome_dir / f"{config.subject_id}-connectome-node-parcellation.nii.gz",
                    )
                    conn_rec = replace(conn_rec, outputs=_publish_connectome_outputs(
                        "streamline_count", conn_raw_outputs, layout, config.subject_id, source=connectome_publish_source))
                tasks.append(conn_rec)
                if run_sift2 and primary_tractography_backend == 'csd_act' and sift2_weights_valid:
                    weighted = run_connectome(
                        ConnectomeConfig(
                            subject_id=config.subject_id,
                            tractography_path=tractogram,
                            parcellation_path=parcellation,
                            output_dir=sift2_connectome_dir,
                            metric="sift2_weighted_streamline_count",
                            sift2_weights_path=sift2_weights,
                            backend=config.connectome_backend,
                            mrtrix_bin_dir=config.mrtrix_bin_dir,
                            compress_mrtrix_dense=config.connectome_compress_mrtrix_dense,
                            execute=True,
                        ),
                        log=log,
                    )
                    s2_rec = _task_from_result("connectome.sift2_weighted", weighted)
                    if s2_rec.status in {"completed", "skipped"}:
                        s2_raw_outputs = dict(s2_rec.outputs)
                        s2_raw_outputs.setdefault(
                            "node_parcellation_path",
                            sift2_connectome_dir / f"{config.subject_id}-connectome-node-parcellation.nii.gz",
                        )
                        s2_rec = replace(s2_rec, outputs=_publish_connectome_outputs(
                            "sift2_weighted_streamline_count", s2_raw_outputs, layout, config.subject_id,
                            source=connectome_publish_source))
                    tasks.append(s2_rec)
                    weighted_connectome_handled = True

        sift2_should_run = (
            not weighted_connectome_handled
            and run_sift2
            and primary_tractography_backend == 'csd_act'
            and (sift2_weights_valid or explicit_connectome_metrics)
        )
        if sift2_should_run:
            sift2_qc = sift2_connectome_dir / f"{config.subject_id}-connectome-sift2_weighted_streamline_count_qc.json"
            sift2_matrix = sift2_connectome_dir / f"{config.subject_id}-connectome-sift2_weighted_streamline_count.csv"
            sift2_nodes = sift2_connectome_dir / f"{config.subject_id}-connectome-nodes.tsv"
            if sift2_weights_valid and config.resume and _connectome_complete(
                sift2_qc,
                sift2_matrix,
                sift2_nodes,
                manifest_path=sift2_connectome_dir / f"{config.subject_id}-connectome-sift2_weighted_streamline_count_manifest.json",
                tractography=tractogram,
                parcellation=parcellation,
                sift2_weights=sift2_weights,
                backend=config.connectome_backend,
                compress_mrtrix_dense=config.connectome_compress_mrtrix_dense,
                metric="sift2_weighted_streamline_count",
            ):
                published_s2 = _publish_connectome_outputs(
                    "sift2_weighted_streamline_count",
                    {
                        "matrix_path": sift2_matrix,
                        "nodes_path": sift2_nodes,
                        "node_parcellation_path": sift2_connectome_dir / f"{config.subject_id}-connectome-node-parcellation.nii.gz",
                    },
                    layout,
                    config.subject_id,
                    source=connectome_publish_source,
                )
                tasks.append(
                    ProductTaskRecord(
                        name="connectome.sift2_weighted",
                        status="skipped",
                        reason="completed outputs found",
                        qc_path=sift2_qc,
                        manifest_path=sift2_connectome_dir / f"{config.subject_id}-connectome-sift2_weighted_streamline_count_manifest.json",
                        outputs=published_s2,
                    )
                )
            elif not config.execute:
                tasks.append(ProductTaskRecord(name="connectome.sift2_weighted", status="planned", reason="execute=False"))
            elif parcellation is None:
                tasks.append(ProductTaskRecord(name="connectome.sift2_weighted", status="blocked", reason="missing parcellation"))
            elif not tractogram.is_file():
                tasks.append(ProductTaskRecord(name="connectome.sift2_weighted", status="blocked", reason="missing TCK tractogram"))
            elif not sift2_weights_valid:
                sift2_block_reason = sift2_invalid_reason or "SIFT2 weights do not match current tractogram"
                tasks.append(ProductTaskRecord(name="connectome.sift2_weighted", status="blocked", reason=sift2_block_reason))
            else:
                from connectome import ConnectomeConfig, run_connectome

                if not run_fiber_count:
                    _emit(f"[Orchestrator] Running connectome {run_name}", log)
                    task_started = _start_task_timer(f"connectome {run_name}", log)
                weighted = run_connectome(
                    ConnectomeConfig(
                        subject_id=config.subject_id,
                        tractography_path=tractogram,
                        parcellation_path=parcellation,
                        output_dir=sift2_connectome_dir,
                        metric="sift2_weighted_streamline_count",
                        sift2_weights_path=sift2_weights,
                        backend=config.connectome_backend,
                        mrtrix_bin_dir=config.mrtrix_bin_dir,
                        compress_mrtrix_dense=config.connectome_compress_mrtrix_dense,
                        execute=True,
                    ),
                    log=log,
                )
                if not run_fiber_count:
                    _finish_task_timer(f"connectome {run_name}", task_started, log)
                s2_rec = _task_from_result("connectome.sift2_weighted", weighted)
                if s2_rec.status in {"completed", "skipped"}:
                    s2_raw_outputs = dict(s2_rec.outputs)
                    s2_raw_outputs.setdefault(
                        "node_parcellation_path",
                        sift2_connectome_dir / f"{config.subject_id}-connectome-node-parcellation.nii.gz",
                    )
                    s2_rec = replace(s2_rec, outputs=_publish_connectome_outputs(
                        "sift2_weighted_streamline_count", s2_raw_outputs, layout, config.subject_id,
                        source=connectome_publish_source))
                tasks.append(s2_rec)

    execution_seconds = time.monotonic() - execution_started
    metadata_started = time.monotonic()
    normalized_task_records = _write_normalized_task_records(
        layout=layout,
        run_name=run_name,
        config=config,
        tasks=tasks,
        plan=plan,
        orchestration_manifest_path=manifest_path,
    )
    archived_outputs = (
        archive_development_outputs(
            subject_root,
            output_root=output_root,
            current_run_name=run_name,
            current_tractography_backend=primary_tractography_backend,
            # Run folders are stable references for QC, bundles and scene loading.
            # Changing the backend must not move another completed run's files.
            archive_alternate_tractograms=False,
        )
        if config.execute
        else {}
    )
    if config.execute:
        write_qc_text_summaries(
            layout.qc,
            tasks,
            subject_id=config.subject_id,
            run_name=run_name,
            subject_root=subject_root,
            cache_root=layout.cache,
        )
    output_tree_audit = _audit_output_tree(layout, subject_id=config.subject_id, selected_targets=targets)
    output_tree_semantics = _write_output_tree_semantics(
        layout=layout,
        subject_id=config.subject_id,
        requested_targets=targets,
        run_targets=run_targets,
        tasks=tasks,
    )
    task_payloads = []
    for task in tasks:
        payload = {
            "name": task.name,
            "status": task.status,
            "reason": task.reason,
            "manifest_path": task.manifest_path.as_posix() if task.manifest_path else None,
            "qc_path": task.qc_path.as_posix() if task.qc_path else None,
            "outputs": task.outputs,
            "started_at": task.started_at,
            "ended_at": task.ended_at,
            "runtime_seconds": task.runtime_seconds,
            **_task_provenance(plan, task.name),
            **({"regional_statistics": task.regional_statistics} if task.regional_statistics else {}),
        }
        payload.update(
            {
                f"normalized_{key}": value
                for key, value in normalized_task_records.get(task.name, {}).items()
            }
        )
        task_payloads.append(payload)

    elapsed_seconds = time.monotonic() - start
    performance_profile = _build_performance_profile(
        layout=layout,
        run_name=run_name,
        tasks=tasks,
        orchestration_elapsed_seconds=elapsed_seconds,
    )
    phase_timings = dict(planning=planning_seconds, input_preparation_and_validation=input_seconds,
                         product_execution=execution_seconds, metadata_and_profile=time.monotonic() - metadata_started)

    from shared.brain_mask import pnl_route_record, resolve_pnl_mask_route
    manifest = {
        "kind": "slicerddsurfer_product_orchestration",
        "version": 1,
        "status": (
            "failed"
            if any(task.status in {"failed", "partial_failed"} for task in tasks)
            else "completed_with_blocks"
            if any(task.status == "blocked" for task in tasks)
            else "completed"
            if config.execute
            else "planned"
        ),
        "subject_id": config.subject_id,
        "subject_root": subject_root.as_posix(),
        "output_root": output_root.as_posix() if output_root is not None else layout.outputs.as_posix(),
        "targets": list(targets),
        "run_targets": list(run_targets),
        "closure": {"required_by": {key: list(value) for key, value in config.target_required_by.items()}},
        "run_plan_path": plan.run_plan_path.as_posix(),
        "previous_run_records": {key: value.as_posix() for key, value in previous_run_records.items()},
        "run_plan_summary": plan.to_dict()["summary"],
        "output_tree_audit_path": output_tree_audit.get("path"),
        "output_tree_warnings": output_tree_audit.get("warnings", []),
        "output_tree_semantics_path": output_tree_semantics.get("path"),
        "output_tree_semantics_summary": {
            "states": {
                state: sum(1 for entry in output_tree_semantics.get("entries", []) if entry.get("state") == state)
                for state in sorted({entry.get("state") for entry in output_tree_semantics.get("entries", [])})
            }
        },
        "archived_development_outputs": {key: value.as_posix() for key, value in archived_outputs.items()},
        "preflight_blocked_targets": preflight_blocked_targets,
        "input_validation_path": input_validation_path.as_posix() if input_validation_path else None,
        "input_blocked_targets": input_blocked_targets,
        "preflight_blocked_by_backend": config.preflight_blocked_by_backend,
        "run_name": run_name,
        "tractography_backend": config.tractography_backend,
        "bundle_tractography_backend": config.bundle_tractography_backend,
        "bundle_sources": _recorded_bundle_sources(config),
        "ukf_parameters": config.ukf_parameters,
        "csd_act_parameters": config.csd_act_parameters,
        "dti_parameters": config.dti_parameters,
        "saf_parameters": config.saf_parameters,
        "ukf_executable": str(config.ukf_executable) if config.ukf_executable else None,
        "primary_tractography_backend": primary_tractography_backend,
        "bundle_backend": config.bundle_backend,
        "wmql_query_preset": config.wmql_query_preset,
        "wmql_python_executable": _optional_interpreter(config.wmql_python_executable).as_posix() if config.wmql_python_executable else None,
        "wmql_atlas_mode": config.wmql_atlas_mode,
        "wma_atlas": config.wma_atlas,
        "wmql_query_selection": list(config.wmql_query_selection),
        "max_parallel_models": config.max_parallel_models,
        "bundle_backends": list(bundle_backends),
        "execute": config.execute,
        "resume": config.resume,
        "brain_mask_backend": config.brain_mask_backend,
        "brain_mask_device": config.brain_mask_device,
        "brain_mask_path": (
            Path(analysis_inputs["mask"]).as_posix()
            if analysis_inputs.get("mask") and Path(analysis_inputs["mask"]).is_file()
            else None
        ),
        "pnl_mask_route": config.pnl_mask_route,
        # SC-1b / F2: the route that this run requested for the pnl_cnn backend. It is not the route of the mask
        # that was consumed (a supplied or cached mask has its own); the run record reads that from the mask receipt.
        **({"brain_mask_route_requested": pnl_route_record(resolve_pnl_mask_route(config.pnl_mask_route))}
           if config.brain_mask_backend == "pnl_cnn" else {}),
        "brain_mask_configuration": {
            name: str(getattr(config, name)) if getattr(config, name) else None
            for name in ("pnl_mask_python", "pnl_mask_script", "pnl_mask_model_dir", "pnl_mask_ants_bin_dir")
        },
        "preprocessing_force": config.preprocessing_force,
        "preprocessing_dipy_run_gibbs": config.preprocessing_dipy_run_gibbs,
        "preprocessing_mrtrix_bin_dir": config.preprocessing_mrtrix_bin_dir.as_posix() if config.preprocessing_mrtrix_bin_dir else None,
        "preprocessing_fsl_bin_dir": config.preprocessing_fsl_bin_dir.as_posix() if config.preprocessing_fsl_bin_dir else None,
        "preprocessing_execution_backend": config.preprocessing_execution_backend,
        "preprocessing_reverse_phase_b0": config.preprocessing_reverse_phase_b0.as_posix() if config.preprocessing_reverse_phase_b0 else None,
        "preprocessing_phase_encoding_direction": config.preprocessing_phase_encoding_direction,
        "preprocessing_readout_time": config.preprocessing_readout_time,
        "preprocessing_eddy_threads": config.preprocessing_eddy_threads,
        "preprocessing_eddy_second_level_model": config.preprocessing_eddy_second_level_model,
        **({"preprocessing_stages": config.preprocessing_stages} if config.preprocessing_stages is not None else {}),
        "microstructure_fit_method": config.microstructure_fit_method,
        "microstructure_run_free_water": config.microstructure_run_free_water,
        "microstructure_run_noddi": config.microstructure_run_noddi,
        "microstructure_run_dki": config.microstructure_run_dki,
        "microstructure_run_ifw": config.microstructure_run_ifw,
        "microstructure_ifw_echo_time_ms": config.microstructure_ifw_echo_time_ms,
        "microstructure_ifw_t2_gm_ms": config.microstructure_ifw_t2_gm_ms,
        "microstructure_ifw_t2_csf_ms": config.microstructure_ifw_t2_csf_ms,
        "microstructure_dki_fit_method": config.microstructure_dki_fit_method,
        "microstructure_dki_execution": config.microstructure_dki_execution,
        "wma_num_threads": config.wma_num_threads,
        "microstructure_dki_matlab_executable": str(config.microstructure_dki_matlab_executable) if config.microstructure_dki_matlab_executable else None,
        "microstructure_dki_mkcurve_root": str(config.microstructure_dki_mkcurve_root) if config.microstructure_dki_mkcurve_root else None,
        "microstructure_free_water_chunk_size": config.microstructure_free_water_chunk_size,
        "microstructure_free_water_engine": config.microstructure_free_water_engine,
        "microstructure_free_water_n_jobs": config.microstructure_free_water_n_jobs,
        "microstructure_free_water_vox_per_chunk": config.microstructure_free_water_vox_per_chunk,
        "microstructure_free_water_max_fraction_for_tissue": config.microstructure_free_water_max_fraction_for_tissue,
        "microstructure_stages": [
            stage
            for stage, enabled in (
                ("dti", True),
                ("freewater", config.microstructure_run_free_water),
                ("noddi", config.microstructure_run_noddi),
                ("dki", config.microstructure_run_dki),
                ("ifw", config.microstructure_run_ifw),
            )
            if enabled
        ],
        "postprocess_native_dir": config.postprocess_native_dir.expanduser().resolve().as_posix() if config.postprocess_native_dir else None,
        "postprocess_mri_dir": config.postprocess_mri_dir.expanduser().resolve().as_posix() if config.postprocess_mri_dir else None,
        "postprocess_backend_root": config.postprocess_backend_root.expanduser().resolve().as_posix() if config.postprocess_backend_root else None,
        "postprocess_mode": config.postprocess_mode,
        "postprocess_python_bin": _optional_interpreter(config.postprocess_python_bin).as_posix() if config.postprocess_python_bin else None,
        "postprocess_freesurfer_home": config.postprocess_freesurfer_home.expanduser().resolve().as_posix() if config.postprocess_freesurfer_home else None,
        "postprocess_runtime": config.postprocess_runtime.expanduser().resolve().as_posix() if config.postprocess_runtime else None,
        "postprocess_license_file": config.postprocess_license_file.expanduser().resolve().as_posix() if config.postprocess_license_file else None,
        "postprocess_atlases": list(config.postprocess_atlases) if config.postprocess_atlases else None,
        "postprocess_force": config.postprocess_force,
        "atlas_t2": atlas_t2.as_posix(),
        "model_assets_dir": model_assets_dir.as_posix() if model_assets_dir else None,
        "ddseg_device": config.ddseg_device,
        "surface_device": config.surface_device,
        "surface_atlas_t2": config.surface_atlas_t2.expanduser().resolve().as_posix() if config.surface_atlas_t2 else None,
        "surface_python_bin": _optional_interpreter(config.surface_python_bin).as_posix() if config.surface_python_bin else None,
        "surface_precision": config.surface_precision,
        "surface_cpu_threads": config.surface_cpu_threads,
        "surface_max_gpu_gib": config.surface_max_gpu_gib,
        "resolved_ddseg_device": ddseg_device,
        "resolved_surface_device": surface_device,
        "select_streamlines": config.select_streamlines,
        "dti_min_length_mm": config.dti_min_length_mm,
        "dti_max_length_mm": config.dti_max_length_mm,
        "mrtrix_nthreads": config.mrtrix_nthreads,
        "mrtrix_random_seed": config.mrtrix_random_seed,
        "tractography_seeding": config.tractography_seeding,
        "ddseg_min_wm_dice": config.ddseg_min_wm_dice,
        "allow_anatomy_space_mismatch": config.allow_anatomy_space_mismatch,
        "allow_act_ddseg_only": config.allow_act_ddseg_only,
        "anatomy_input": "preprocessed DWI when preprocessing completed, else raw input (DDSeg/DDParcel/DDSurfer)",
        "connectome_backend": config.connectome_backend,
        "connectome_compress_mrtrix_dense": config.connectome_compress_mrtrix_dense,
        **({"connectome_metrics": config.connectome_metrics} if config.connectome_metrics is not None else {}),
        "saf_fs_dir": config.saf_fs_dir.expanduser().resolve().as_posix() if config.saf_fs_dir else None,
        "saf_pregenerated_tractogram": config.saf_pregenerated_tractogram.expanduser().resolve().as_posix() if config.saf_pregenerated_tractogram else None,
        "saf_surface_space": "native_dMRI",
        "saf_mrtrix_prefix": config.saf_mrtrix_prefix,
        "wma_input_tractography": wma_input_tractography.as_posix() if wma_input_tractography else None,
        "wma_atlas_dir": config.wma_atlas_dir.expanduser().resolve().as_posix() if config.wma_atlas_dir else None,
        "wma_root": config.wma_root.expanduser().resolve().as_posix() if config.wma_root else None,
        "wma_use_virtual_x": config.wma_use_virtual_x,
        "wma_export_diffusion_measures": config.wma_export_diffusion_measures,
        "fiber_tract_measurements_cli": config.fiber_tract_measurements_cli.expanduser().resolve().as_posix() if config.fiber_tract_measurements_cli else None,
        "tractcloud_input_tractography": tractcloud_input_tractography.as_posix() if tractcloud_input_tractography else None,
        "tractcloud_root": config.tractcloud_root.expanduser().resolve().as_posix() if config.tractcloud_root else None,
        "tractcloud_python_executable": _optional_interpreter(config.tractcloud_python_executable).as_posix() if config.tractcloud_python_executable else None,
        "tractcloud_data_dir": config.tractcloud_data_dir.expanduser().resolve().as_posix() if config.tractcloud_data_dir else None,
        "tractcloud_device": config.tractcloud_device,
        "resolved_tractcloud_device": tractcloud_device,
        "tractcloud_batch_size": config.tractcloud_batch_size,
        "tractcloud_random_seed": config.tractcloud_random_seed,
        "elapsed_seconds": elapsed_seconds,
        "phase_timings_seconds": phase_timings,
        "performance_profile_path": performance_profile.get("path"),
        "performance_profile": performance_profile,
        "tasks": task_payloads,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest['wall_time_seconds'] = time.monotonic() - start
    manifest['wall_time_scope'] = 'Orchestrator planning through product execution; final telemetry write, CLI preflight and GUI loading are outside this interval.'
    performance_profile['phase_timings_seconds'] = dict(phase_timings)
    performance_profile['wall_time_seconds'] = manifest['wall_time_seconds']
    performance_profile['wall_time_scope'] = manifest['wall_time_scope']
    Path(performance_profile['path']).write_text(json.dumps(performance_profile, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    from shared.qc_utils import build_manifest_artifact_fingerprints

    attempt = _ORCHESTRATION_ATTEMPT.get() or _new_orchestration_attempt(run_name)
    run_id = attempt.run_id
    manifest["run_id"] = run_id
    out_fps, qc_fps = build_manifest_artifact_fingerprints(manifest, run_id=run_id)
    manifest["output_fingerprints"] = out_fps
    manifest["qc_fingerprints"] = qc_fps
    tmp_manifest = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.tmp")
    try:
        tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)
    finally:
        tmp_manifest.unlink(missing_ok=True)
    if config.execute and config.write_run_record:
        _write_run_record_best_effort(manifest_path, log)  # D6/C40: after every manifest is final
    return ProductOrchestratorResult(
        subject_id=config.subject_id,
        subject_root=subject_root,
        run_manifest_path=manifest_path,
        tasks=tuple(tasks),
        run_plan_path=plan.run_plan_path,
    )


def run_subject_products(
    config: ProductOrchestratorConfig,
    *,
    log: Optional[Callable[[str], None]] = None,
) -> ProductOrchestratorResult:
    """Run products while preserving a failed manifest if any stage raises."""

    from contextlib import nullcontext
    from shared.workspace_lock import WorkspaceLockError, subject_workspace_lock

    _CURRENT_STAGE.set("")
    prev_recorded_token = _FAILURE_RECORDED_EXC.set(None)
    attempt_token = _ORCHESTRATION_ATTEMPT.set(_new_orchestration_attempt(normalize_run_name(config.run_name)))
    try:
        fresh_closure = not config.closure_applied  # Q1: multi-tracking children arrive already closed
        config = _with_closure(config)
        notice = closure_notice_for(config)
        if fresh_closure and notice and config.execute:
            # Plan-only runs keep stdout as pure JSON, so the notice is written for real runs only.
            _emit("[Targets] " + notice, log)
        _validate_bundle_tractography_source(config)
        from shared.pipeline import resolve_subject_root_dir
        resolved_subject_root = resolve_subject_root_dir(config.subject_root, config.subject_id)
        if resolved_subject_root != config.subject_root:
            config = replace(config, subject_root=resolved_subject_root)
        from shared.convertible_input import find_convertible_input, prepare_convertible_root
        raw_subject_root = config.subject_root.expanduser()
        lock_base = raw_subject_root.parent if raw_subject_root.is_file() else raw_subject_root
        lock_eligible = bool(config.execute) and (
            raw_subject_root.exists()
            or (config.output_root is not None and config.output_root.expanduser().exists())
        )
        early_lock = (
            subject_workspace_lock(
                subject_layout(lock_base.resolve(), output_root=config.output_root),
                subject_id=config.subject_id,
                run_name=normalize_run_name(config.run_name),
            )
            if lock_eligible
            else nullcontext()
        )
        with early_lock:
            try:
                target_workspace = (
                    subject_layout(config.subject_root, output_root=config.output_root).workspace_root
                    if config.output_root is not None
                    else None
                )
                if config.execute:
                    if not config.subject_id.strip() or config.select_streamlines <= 0:
                        raise ValueError("subject_id is required and select_streamlines must be positive")
                    _normalize_targets(config)
                    if find_convertible_input(config.subject_root) is not None:
                        mrconvert_exe = None
                        if config.mrtrix_bin_dir is not None:
                            candidate = Path(config.mrtrix_bin_dir).expanduser() / (
                                "mrconvert.exe" if os.name == "nt" else "mrconvert"
                            )
                            if candidate.is_file():
                                mrconvert_exe = candidate
                        prepared_root = prepare_convertible_root(
                            config.subject_root,
                            config.subject_id,
                            mrconvert=mrconvert_exe,
                            log=log,
                            target_root=target_workspace,
                        )
                        if prepared_root != config.subject_root.expanduser().resolve():
                            config = replace(config, subject_root=prepared_root)
                    else:
                        from shared.dicom_input import prepare_dicom_root
                        dicom_record = prepare_dicom_root(
                            config.subject_root,
                            config.subject_id,
                            log=log,
                            target_root=target_workspace,
                        )
                        if dicom_record is not None:
                            config = replace(config, subject_root=target_workspace or lock_base)
                elif config.subject_root.is_file() and config.output_root is None:
                    # Keep the selected image for planning, but put outputs beside it.
                    config = replace(config, output_root=config.subject_root.parent / "outputs")
                config = _with_preprocessing_pe_decision(config)
                from shared.diffusion_io import subject_cache_root
                cache_root = subject_layout(config.subject_root, output_root=config.output_root).cache
                with subject_cache_root(cache_root):
                    use_multi, config = _uses_multi_tracking_variants(config)
                    if use_multi:
                        from shared.multi_tracking import run
                        return run(config, log=log)
                    return _run_subject_products_impl(config, log=log)
            except WorkspaceLockError:
                raise
            except Exception as exc:
                stage = _CURRENT_STAGE.get()
                if _FAILURE_RECORDED_EXC.get() is not exc:
                    _mark_orchestration_failed_under_lock(config, exc, stage)
                    _FAILURE_RECORDED_EXC.set(exc)
                if stage:
                    _emit(stage_failure_text(stage, exc, config.output_root), log)  # LE-6: the log line names the stage
                raise
    except WorkspaceLockError:
        raise
    except Exception as exc:
        if _FAILURE_RECORDED_EXC.get() is not exc:
            stage = _CURRENT_STAGE.get()
            _mark_orchestration_failed_under_lock(config, exc, stage)
            _FAILURE_RECORDED_EXC.set(exc)
            if stage:
                _emit(stage_failure_text(stage, exc, config.output_root), log)  # LE-6: the log line names the stage
        raise
    finally:
        _ORCHESTRATION_ATTEMPT.reset(attempt_token)
        _FAILURE_RECORDED_EXC.reset(prev_recorded_token)
