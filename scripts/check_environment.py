#!/usr/bin/env python3
"""Standalone DSpace environment check CLI (interactive or JSON request/result worker)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.environment import (
    EnvironmentDoctorConfig,
    run_environment_doctor,
    summarize_environment_doctor,
    write_environment_report,
)
from shared.environment_check import config_from_dict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, help="Optional JSON request payload path (worker mode).")
    parser.add_argument("--result", type=Path, help="Optional JSON result output path (worker mode).")
    parser.add_argument(
        "--targets",
        default="microstructure",
        help="Comma-separated targets to inspect in interactive mode (default: microstructure).",
    )
    parser.add_argument(
        "--microstructure-stages",
        default="dti,freewater,dki",
        help="Comma-separated microstructure stages to inspect in interactive mode.",
    )
    parser.add_argument(
        "--brain-mask-backend",
        default="provided",
        help="Brain mask backend to inspect in interactive mode (default: provided; options: provided, pnl_cnn).",
    )
    parser.add_argument("--json", action="store_true", help="Print the full JSON report in interactive mode.")
    args = parser.parse_args(argv)

    if args.request is not None:
        if args.result is None:
            parser.error("--result is required when --request is provided.")
        config = config_from_dict(json.loads(args.request.read_text(encoding="utf-8")))
        print("[Check] Checking selected dependencies; no installation or scientific processing.", flush=True)
        report = run_environment_doctor(
            config,
            progress_callback=lambda idx, total, label: print(f"[Check] ({idx}/{total}) {label}", flush=True),
        )
        write_environment_report(report, config.output_dir)
        temporary = args.result.with_suffix(".tmp")
        temporary.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.result)
        print(f"[Check] Complete: {report.blocker_count} required item(s) missing.", flush=True)
        return 0

    targets = tuple(item.strip() for item in args.targets.split(",") if item.strip()) or ("microstructure",)
    stages = {item.strip().lower() for item in args.microstructure_stages.split(",") if item.strip()} or {"dti"}
    config = EnvironmentDoctorConfig(
        targets=targets,
        repo_root=Path(__file__).resolve().parents[1],
        run_free_water=("freewater" in stages or "free_water" in stages or "all" in stages),
        run_noddi=("noddi" in stages or "all" in stages),
        run_dki=("dki" in stages or "all" in stages),
        brain_mask_backend=args.brain_mask_backend,
    )
    report = run_environment_doctor(config)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(summarize_environment_doctor(report))
    return 0 if report.blocker_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
