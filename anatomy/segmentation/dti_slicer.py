"""Pure-Python DTI feature extraction for DDSeg (FA, Trace/MD, E1, E2, E3)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from anatomy.parcellation.conversion.nhdr_write import nhdr_write
from shared.dti_estimator import estimate_file


def run_dti_feature_extraction(
    nii_file: Path,
    bval_file: Path,
    bvec_file: Path,
    output_folder: Path,
    slicer_base: Optional[Path] = None,  # deprecated, unused
    slicer_ext: Optional[Path] = None,  # deprecated, unused
) -> None:
    """Compute native LS DTI scalar maps (``DTI_FA``, ``DTI_MD`` [Trace], ``DTI_E1..E3``) in pure Python."""
    del slicer_base, slicer_ext
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    dti_e3 = output_folder / "DTI_E3.nrrd"
    if dti_e3.exists():
        return

    dwi_nhdr = output_folder / "DWI.nhdr"
    dti_nrrd = output_folder / "DTI.nrrd"
    b0_nrrd = output_folder / "b0.nrrd"
    fa_nrrd = output_folder / "DTI_FA.nrrd"
    md_nrrd = output_folder / "DTI_MD.nrrd"
    e1_nrrd = output_folder / "DTI_E1.nrrd"
    e2_nrrd = output_folder / "DTI_E2.nrrd"
    e3_nrrd = output_folder / "DTI_E3.nrrd"

    nhdr_write(str(nii_file), str(bval_file), str(bvec_file), str(dwi_nhdr))
    # Ensure detached data file path is absolute if nhdr_write wrote a relative basename
    lines = dwi_nhdr.read_text(encoding="utf-8").splitlines()
    resolved_lines = []
    for line in lines:
        if line.startswith("data file:"):
            target = Path(line.split(":", 1)[1].strip())
            if not target.is_absolute():
                cand = output_folder / target
                if not cand.is_file():
                    target = Path(nii_file).resolve()
                else:
                    target = cand.resolve()
            resolved_lines.append(f"data file: {target.as_posix()}")
        else:
            resolved_lines.append(line)
    dwi_nhdr.write_text("\n".join(resolved_lines) + "\n", encoding="utf-8")

    estimate_file(
        dwi_nhdr,
        dti_nrrd,
        b0_nrrd,
        method="LS",
        scalar_outputs=(
            ("FractionalAnisotropy", fa_nrrd),
            ("Trace", md_nrrd),
            ("MaxEigenvalue", e1_nrrd),
            ("MidEigenvalue", e2_nrrd),
            ("MinEigenvalue", e3_nrrd),
        ),
    )

    if not dti_e3.exists():
        raise RuntimeError("Pure-Python DTI parameter extraction failed to produce DTI_E3.nrrd.")
