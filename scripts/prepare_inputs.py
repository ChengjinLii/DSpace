#!/usr/bin/env python3
"""Prepare DICOM, NIfTI or NRRD diffusion inputs for SlicerDSpace."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.input_import import InputImportConfig, detect_import_source_kind, prepare_inputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize external diffusion inputs into the SlicerDSpace subject-root layout: "
            "input/data.nii.gz, input/bvals, input/bvecs, optional input/dwi.json and optional mask."
        )
    )
    parser.add_argument("--source", required=True, type=Path, help="DICOM folder, DWI NIfTI, NRRD/NHDR, or canonical subject root.")
    parser.add_argument("--subject-root", type=Path, help="Destination SlicerDSpace subject root.")
    parser.add_argument("--subject-id", help="Subject identifier recorded in the import manifest.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--list-dicom-series", action="store_true", help="Scan a DICOM folder and print series UIDs without converting.")
    selection.add_argument("--dicom-series-uid", help="Import only this DICOM Series Instance UID from the source folder.")
    parser.add_argument("--source-kind", choices=("auto", "canonical", "dicom", "nifti", "nrrd"), default="auto")
    parser.add_argument("--backend", choices=("auto", "copy", "dcm2niix", "mrconvert", "python_nrrd"), default="auto")
    parser.add_argument("--output-kind", choices=("canonical-nifti", "compat-nrrd"), default="canonical-nifti")
    parser.add_argument("--bval", dest="bval_path", type=Path, help="bval sidecar for NIfTI input.")
    parser.add_argument("--bvec", dest="bvec_path", type=Path, help="bvec sidecar for NIfTI input.")
    parser.add_argument("--metadata", dest="metadata_path", type=Path, help="JSON sidecar to copy to input/dwi.json.")
    parser.add_argument("--mask", dest="mask_path", type=Path, help="Optional mask copied to input/nodif_brain_mask.nii.gz.")
    parser.add_argument("--dcm2niix", dest="dcm2niix_executable", type=Path, help="Explicit dcm2niix executable.")
    parser.add_argument("--mrconvert", dest="mrconvert_executable", type=Path, help="Explicit MRtrix3 mrconvert executable.")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned import without running conversion commands.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing canonical input files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    source_kind = args.source_kind
    if source_kind == "auto":
        source_kind = "dicom" if args.list_dicom_series or args.dicom_series_uid else detect_import_source_kind(args.source)
    if not args.list_dicom_series and (args.subject_root is None or not args.subject_id):
        parser.error("--subject-root and --subject-id are required for import")
    selected = None
    if args.list_dicom_series or args.dicom_series_uid:
        if source_kind != "dicom":
            parser.error("DICOM series selection requires a DICOM folder")
        from shared.dicom_input import scan_series
        series = scan_series(args.source.expanduser().resolve())
        if args.list_dicom_series:
            print(json.dumps([{k: v for k, v in item.items() if k != "paths"} for item in series], indent=2))
            return 0
        selected = next((item for item in series if item["uid"] == args.dicom_series_uid), None)
        if selected is None:
            parser.error("Unknown DICOM series UID; use --list-dicom-series to see available series")
    config = InputImportConfig(
        source=args.source.expanduser().resolve(),
        subject_root=args.subject_root,
        subject_id=args.subject_id,
        source_kind=source_kind,
        backend=args.backend,
        output_kind=args.output_kind,
        bval_path=args.bval_path,
        bvec_path=args.bvec_path,
        metadata_path=args.metadata_path,
        mask_path=args.mask_path,
        dcm2niix_executable=args.dcm2niix_executable,
        mrconvert_executable=args.mrconvert_executable,
        dry_run=args.dry_run,
        force=args.force,
    )
    if selected is not None:
        from shared.input_import import import_dicom_series
        manifest = import_dicom_series(config, selected)
    else:
        manifest = prepare_inputs(config)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
