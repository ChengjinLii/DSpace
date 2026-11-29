"""Shared subject-root pipeline helpers for standalone DSpace."""

from .branding import mirror_environment

mirror_environment()

from .pipeline import (
    RawInputBundle,
    NativeDTIBundle,
    RegisteredDTIBundle,
    ensure_native_dti_bundle,
    ensure_registered_dti_bundle,
    find_subject_root,
    inspect_subject_directory,
    is_raw_subject_root,
    resolve_preprocessed_input_bundle,
)
from .dti_estimator import (
    compute_tensor_scalars,
    estimate_file as estimate_dti_file,
    estimate_tensors,
)
from .itk_registration import (
    register_b0_to_atlas,
    resample_volume_with_transform,
    write_inverse_transform,
)
from .validation import InputValidationConfig, InputValidationResult, ValidationIssue, validate_subject_inputs
from .environment import (
    EnvironmentDoctorConfig,
    EnvironmentDoctorResult,
    blocked_target_reasons,
    run_environment_doctor,
    summarize_environment_doctor,
    write_environment_report,
)
from .io_layout import (
    ANATOMY_OUTPUT_NAME,
    LEGACY_ANATOMY_OUTPUT_NAME,
    SubjectIOLayout,
    anatomy_input_dir,
    archive_development_outputs,
    canonical_connectome_output_dir,
    connectome_stage_cache_dir,
    default_task_output_dir,
    default_task_output_dir_for_dependency,
    materialize_canonical_output_tree,
    migrate_subject_output_tree,
    normalize_run_name,
    publish_output_directory_flat,
    publish_output_file,
    subject_layout,
)
from .reporting import SubjectReportPaths, write_subject_reports
from .output_tree_report import OutputTreeReportPaths, write_output_tree_report
from .input_import import InputImportConfig, build_import_plan, detect_import_source_kind, prepare_inputs
from .sample_data import SampleDataEntry, load_sample_data_registry, sample_data_registry_payload
from .orchestrator import (
    ProductOrchestratorConfig,
    ProductOrchestratorResult,
    ProductTaskRecord,
    RunPlanItem,
    RunPlanResult,
    normalize_orchestrator_targets,
    plan_subject_products,
    run_subject_products,
)
from .api import run_subject_workflow

__all__ = [
    "InputValidationConfig",
    "InputValidationResult",
    "InputImportConfig",
    "EnvironmentDoctorConfig",
    "EnvironmentDoctorResult",
    "RawInputBundle",
    "NativeDTIBundle",
    "RegisteredDTIBundle",
    "SubjectIOLayout",
    "SubjectReportPaths",
    "OutputTreeReportPaths",
    "SampleDataEntry",
    "ANATOMY_OUTPUT_NAME",
    "LEGACY_ANATOMY_OUTPUT_NAME",
    "anatomy_input_dir",
    "archive_development_outputs",
    "blocked_target_reasons",
    "canonical_connectome_output_dir",
    "compute_tensor_scalars",
    "connectome_stage_cache_dir",
    "default_task_output_dir",
    "default_task_output_dir_for_dependency",
    "ensure_native_dti_bundle",
    "ensure_registered_dti_bundle",
    "estimate_dti_file",
    "estimate_tensors",
    "find_subject_root",
    "build_import_plan",
    "detect_import_source_kind",
    "inspect_subject_directory",
    "is_raw_subject_root",
    "materialize_canonical_output_tree",
    "migrate_subject_output_tree",
    "normalize_run_name",
    "publish_output_directory_flat",
    "publish_output_file",
    "normalize_orchestrator_targets",
    "register_b0_to_atlas",
    "resample_volume_with_transform",
    "resolve_preprocessed_input_bundle",
    "subject_layout",
    "plan_subject_products",
    "prepare_inputs",
    "run_environment_doctor",
    "run_subject_products",
    "run_subject_workflow",
    "summarize_environment_doctor",
    "validate_subject_inputs",
    "load_sample_data_registry",
    "sample_data_registry_payload",
    "write_environment_report",
    "write_inverse_transform",
    "write_output_tree_report",
    "write_subject_reports",
]
