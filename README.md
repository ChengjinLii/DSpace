<div align="center">

# DSpace (Standalone)

**3D-Slicer-Independent Diffusion MRI Algorithms, Performance Optimizations & Parallel Cohort Scheduling**

[English](README.md) | [简体中文](README.zh-CN.md) | [Preprint (arXiv)](https://arxiv.org/abs/2612.32230) | [Third-Party Notices](THIRD_PARTY_NOTICES.md) | [Citation](#citation)

</div>

---

## Overview

**DSpace** is the standalone, pure-Python extraction of all diffusion MRI (dMRI) algorithms, numerical and GPU performance optimizations, hardware adaptation logic, and multi-subject parallel cohort scheduling originally developed in [SlicerDSpace](https://github.com/NeuroDMRI/SlicerDSpace) — **completely decoupled from 3D Slicer**.

Every module runs natively in standard Python environments (HPC clusters, Linux servers, macOS Apple Silicon, and Windows workstations) with **zero 3D Slicer dependency**:

- No `slicer`, `qt`, `PythonSlicer`, `vtkMRML*`, or `xvfb-run`
- No `DWIToDTIEstimation`, `DiffusionTensorScalarMeasurements`, `libteem`, `BRAINSFit`, `ResampleScalarVectorDWIVolume`, or `DWIConvert`
- Full numerical parity with the original Slicer-hosted pipelines, plus native multi-core, GPU, and adaptive cohort scheduling optimizations intact.

---

## Slicer Decoupling Architecture

All formerly Slicer-dependent primitives have been replaced by clean, tested, pure-Python implementations:

| Former 3D Slicer Dependency | Standalone DSpace Replacement | Verification |
| --- | --- | --- |
| `DWIToDTIEstimation` / `libteem` / `vtkDiffusionTensorMathematics` | [`shared/dti_estimator.py`](shared/dti_estimator.py) — vectorized multi-threaded LS & iteratively reweighted WLS DTI + 19 scalar maps (`FixNegativeEigenvalues`) + DEC + NRRD/NIfTI I/O | `~1e-17` max tensor diff vs Teem 1.12 |
| `BRAINSFit` & `ResampleScalarVectorDWIVolume` | [`shared/itk_registration.py`](shared/itk_registration.py) — SimpleITK two-stage multi-resolution Rigid → Affine Mattes MI registration (`.tfm`), inverse writer, linear/NN resampling & native `.mgz` bridge | Exact RAS↔LPS & `.tfm` compatibility |
| Headless `Slicer --no-main-window` + `xvfb-run` (WMA transform hardening) | [`scripts/run_wma_harden_transform.py`](scripts/run_wma_harden_transform.py) — vectorized SimpleITK + VTK polydata transform hardening (forward/inverse, linear fast-path + nonlinear Gauss-Newton fallback) | `1.4e-14 mm` parity vs MRML `TransformToWorld` |
| `DWIConvert` (NRRD ↔ NIfTI + FSL bval/bvec) | [`shared/input_import.py`](shared/input_import.py) (`python_nrrd`) & [`tractography/ukf.py`](tractography/ukf.py) (`write_lossless_ukf_nrrd`) — exact oblique-grid gradient frame preservation | `<0.01°` oblique gradient angle parity |
| `shared/result_scene.py` (MRML scene fingerprints / LUT) | [`shared/qc_utils.py`](shared/qc_utils.py) — pure-Python FreeSurfer LUT & artifact fingerprinting | Zero MRML dependency |

---

## Algorithms & Optimizations Included

### 1. Preprocessing & Brain Masking
- **DIPY Denoising & Unringing Acceleration** ([`preprocessing/dipy_accel.py`](preprocessing/dipy_accel.py), [`preprocessing/pipeline.py`](preprocessing/pipeline.py)): parallelized MP-PCA and Gibbs unringing with memory-bounded chunking.
- **Eddy / Topup Runtime** ([`preprocessing/fsl_runtime.py`](preprocessing/fsl_runtime.py)): FSL / MRtrix3 execution bridge with phase-encoding validation and thread budgeting.
- **Native PyTorch PNL CNN Brain Mask** ([`shared/pnl_mask_native.py`](shared/pnl_mask_native.py), [`shared/pnl_cnn/`](shared/pnl_cnn/)): SimpleITK + PyTorch 3-axis inference on CUDA, MPS, or CPU with zero Keras/TensorFlow/Slicer requirement.

### 2. T1-Free Anatomical Reconstruction (from dMRI)
- **DDSeg** ([`anatomy/segmentation/`](anatomy/segmentation/)): diffusion-only brain tissue segmentation (WM / GM / CSF) with pure-Python DTI & SimpleITK atlas registration.
- **DDParcel** ([`anatomy/parcellation/`](anatomy/parcellation/)): 101-region anatomical parcellation directly from dMRI.
- **DDSurfer + C++ OpenMP Surface Refinement** ([`anatomy/surface/`](anatomy/surface/)): dual-stream deep cortical surface reconstruction, prebuilt & buildable C++ OpenMP [`surface_refine.cpp`](anatomy/surface/ddsurfer_backend/inference/surface_refine.cpp), and parallel DAG cortical morphometry postprocessing ([`anatomy/surface/postprocess_release.py`](anatomy/surface/postprocess_release.py)).

### 3. Microstructure Modeling & Parallel Solvers
- **Vectorized DTI (LS / WLS)** ([`shared/dti_estimator.py`](shared/dti_estimator.py)): chunked BLAS/NumPy solver with 19 scalar metrics and DEC maps.
- **Accelerated Free Water Imaging (FW-DTI)** ([`microstructure/freewater_wls.py`](microstructure/freewater_wls.py)): C-order column-scaled WLS solver eliminating materialized diagonal-weight matrices, plus serial/joblib/dask/ray dispatch.
- **Interstitial Free Water (iFW)** ([`microstructure/ifw.py`](microstructure/ifw.py)): T2-corrected free water estimation.
- **Accelerated NODDI** ([`microstructure/noddi_accel.py`](microstructure/noddi_accel.py)): optimized AMICO response-kernel and sparse solver pipeline.
- **Chunked Parallel DKI & Pure-Python MK-Curve** ([`microstructure/dki.py`](microstructure/dki.py), [`microstructure/mkcurve.py`](microstructure/mkcurve.py)): dense vectorized kurtosis metrics and QR-accelerated pure-Python MK-Curve with dynamic voxel-chunk work stealing (zero MATLAB requirement, optional MATLAB bridge preserved).
- **Independent-Model Parallel Worker** ([`microstructure/compute_worker.py`](microstructure/compute_worker.py)): concurrent execution of independent microstructure models with strict per-worker BLAS/OpenMP thread capping.

### 4. Tractography, Bundles & Connectome
- **Whole-Brain & ROI-Guided Tractography** ([`tractography/csd.py`](tractography/csd.py), [`tractography/dti.py`](tractography/dti.py), [`tractography/saf.py`](tractography/saf.py), [`tractography/ukf.py`](tractography/ukf.py), [`shared/roi_tracking.py`](shared/roi_tracking.py)): MRtrix3 CSD + ACT + SIFT2, DIPY deterministic DTI, Superficial White Matter (SAF), and standalone UKFTractography with pure-Python lossless NRRD staging.
- **Accelerated White Matter Parcellation**:
  - **WMQL / TractQuerier** ([`tractography/wmql_accel.py`](tractography/wmql_accel.py))
  - **TractCloud GPU & Batched Acceleration** ([`tractography/tractcloud.py`](tractography/tractcloud.py))
  - **WhiteMatterAnalysis (WMA) Native Optimizations** ([`tractography/wma.py`](tractography/wma.py), [`tractography/wma_preprocessing.py`](tractography/wma_preprocessing.py), [`tractography/wma_transform.py`](tractography/wma_transform.py), [`tractography/wma_fibers.py`](tractography/wma_fibers.py)): bulk fiber length filtering, vectorized `vtkTransform` point transforms, bounded bulk `FiberArray` conversion, atlas registration caching, and pure-Python SimpleITK+VTK transform hardening.
- **Structural Connectome & Region Analysis** ([`connectome/pipeline.py`](connectome/pipeline.py), [`shared/region_analysis.py`](shared/region_analysis.py)).

### 5. Parallel Cohort Scheduling & Hardware Adaptation
- **Adaptive & Resource-Aware Cohort Scheduler** ([`scripts/run_batch_pipeline.py`](scripts/run_batch_pipeline.py), [`shared/cohort_schedule.py`](shared/cohort_schedule.py), [`shared/cohort_planning.py`](shared/cohort_planning.py)):
  - CPU-first fair backfilling (`--scheduler adaptive`) and first-fit resource admission (`--scheduler resources`)
  - Joint CPU thread, RAM (GiB), I/O slot, and GPU slot admission control across concurrent subjects
  - Historical memory/runtime telemetry feedback (`resource_history.json`) and `--low-memory` mode for 8–16 GiB hosts
  - Built-in micro-benchmark calibration (`--autotune`, [`scripts/autotune_batch.py`](scripts/autotune_batch.py))
- **Dynamic Hardware Adaptation** ([`shared/hardware_adapt.py`](shared/hardware_adapt.py), [`shared/compute_schedule.py`](shared/compute_schedule.py)): automatic CPU/NUMA/cgroup/VRAM detection, BLAS/OpenMP oversubscription guard, CUDA/MPS/CPU device selection, atomic product staging ([`shared/product_staging.py`](shared/product_staging.py)), and cross-process workspace/cache locks ([`shared/workspace_lock.py`](shared/workspace_lock.py), [`shared/cache_lock.py`](shared/cache_lock.py)).

---

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/ChengjinLii/DSpace.git
cd DSpace

# Core standalone installation (DTI, FW, DKI/MK-Curve, ITK registration, VTK hardening, scheduling)
pip install -e .

# Optional: deep-learning stages (DDSeg, DDParcel, DDSurfer, PNL CNN, TractCloud)
# Install PyTorch matching your CUDA / MPS / CPU platform first if using GPU:
pip install -e ".[dl]"

# Optional: NODDI (AMICO) and developer test tools
pip install -e ".[noddi,dev]"
```

Download pretrained deep-learning model assets (when running DDSeg / DDParcel / DDSurfer / PNL CNN):

```bash
dspace-download-models --profile core --asset-root /path/to/dspace_models
```

Check your environment:

```bash
dspace-check-env
```

---

## Quick Start

### Subject Directory Layout

Place standard FSL-format diffusion inputs in `<subject_root>/input/` (or pass a NRRD/NHDR/DICOM input to `dspace-prepare-inputs`):

```text
sub-01/
└── input/
    ├── data.nii.gz
    ├── bvals
    └── bvecs
```

### Single-Subject CLI (`dspace` or `run_subject_pipeline.py`)

For a DICOM export, keep one subject and visit per folder, including its subfolders.
List the series, then replace `SERIES_UID` with the UID of the original directional
diffusion acquisition. The import writes the 4D DWI, FSL gradients and any available
acquisition JSON under `/data/sub-01/input/`.

```bash
dspace-prepare-inputs --source /data/dicom/sub-01 --list-dicom-series
dspace-prepare-inputs --source /data/dicom/sub-01 --dicom-series-uid SERIES_UID \
  --subject-root /data/sub-01 --subject-id sub-01
```

```bash
# Dry-run plan (no execution)
dspace --subject-root /data/sub-01 --targets microstructure --microstructure-stages dti,freewater,dki --plan

# Execute microstructure (DTI + Free Water + DKI/MK-Curve) natively in Python
dspace --subject-root /data/sub-01 \
  --targets microstructure \
  --microstructure-stages dti,freewater,dki \
  --dki-fit-method MKCURVE \
  --brain-mask-backend provided \
  --execute

# Run full T1-free anatomy + microstructure + tractography + bundles + connectome
dspace --subject-root /data/sub-01 \
  --all \
  --model-assets-dir /path/to/dspace_models \
  --execute
```

### Parallel Cohort Batch Runner (`dspace-batch` or `scripts/run_batch_pipeline.py`)

```bash
# Adaptive CPU/RAM/GPU-aware fair-backfilling cohort scheduler
dspace-batch \
  --batch-root /data/cohort \
  --output-root /data/cohort_outputs \
  --scheduler adaptive \
  --resource-budget 80% \
  --execute \
  --targets microstructure \
  --microstructure-stages dti,freewater,dki

# With one-time micro-benchmark autotuning of per-stage thread/worker profiles
dspace-batch \
  --batch-root /data/cohort \
  --output-root /data/cohort_outputs \
  --scheduler adaptive \
  --autotune \
  --execute \
  --targets microstructure --microstructure-stages dti,dki
```

### Python API Examples

```python
from pathlib import Path
from shared.dti_estimator import estimate_file
from shared.itk_registration import register_b0_to_atlas, resample_volume_with_transform

# 1. Pure-Python vectorized WLS DTI + FA/MD/AD/RD/DEC (Teem-parity, zero Slicer)
estimate_file(
    dwi_path=Path("sub-01/dwi.nhdr"),
    tensor_path=Path("out/DTI.nrrd"),
    baseline_path=Path("out/b0.nrrd"),
    method="wls",
    scalar_outputs={
        "FractionalAnisotropy": Path("out/DTI_FA.nrrd"),
        "MeanDiffusivity": Path("out/DTI_MD.nrrd"),
        "AxialDiffusivity": Path("out/DTI_AD.nrrd"),
        "RadialDiffusivity": Path("out/DTI_RD.nrrd"),
    },
    dec_path=Path("out/DTI_DEC.nrrd"),
)

# 2. Pure-Python SimpleITK Rigid -> Affine registration + resampling
tfm = register_b0_to_atlas(
    fixed_path=Path("atlas_T2.nii.gz"),
    moving_path=Path("out/b0.nrrd"),
    output_transform_path=Path("out/atlas_to_b0.tfm"),
)
resample_volume_with_transform(
    input_path=Path("out/DTI_FA.nrrd"),
    reference_path=Path("atlas_T2.nii.gz"),
    transform_path=tfm,
    output_path=Path("out/DTI_FA_in_atlas.nii.gz"),
)
```

---

## Testing & Verification

Run the full standalone test suite (including the zero-Slicer AST audit, DTI parity, SimpleITK registration/resampling, VTK transform hardening, oblique NRRD import, adaptive cohort scheduling, and end-to-end single-subject & multi-subject synthetic pipeline runs):

```bash
pytest -v tests/
```

---

## Benchmarks

Standalone performance benchmark scripts are preserved under [`scripts/`](scripts/):

- `scripts/benchmark_five_module_optimizations.py`
- `scripts/benchmark_cohort_schedule.py` & `scripts/benchmark_cohort_harness.py`
- `scripts/benchmark_freewater_dispatch.py` & `scripts/benchmark_freewater_protocol.py`
- `scripts/benchmark_dki_dense_metrics.py` & `scripts/benchmark_mkcurve_qr.py`
- `scripts/benchmark_wma_fibers.py` & `scripts/benchmark_wma_transform.py`
- `scripts/benchmark_diffusion_chunk_io.py`

---

## Citation

If you use DSpace in your research, please cite the SlicerDSpace preprint
([arXiv:2612.32230](https://arxiv.org/abs/2612.32230),
[DOI: 10.48550/arXiv.2612.32230](https://doi.org/10.48550/arXiv.2612.32230);
structured metadata in [`CITATION.cff`](CITATION.cff)) along with the component methods used in your analysis ([DDSurfer](https://doi.org/10.1002/advs.76596), [DDSeg](https://doi.org/10.1016/j.neuroimage.2021.117934), and [DDParcel](https://doi.org/10.1109/TMI.2023.3331691)):

```bibtex
@misc{li2026slicerdspacediffusionmriframework,
  title         = {SlicerDSpace: A Diffusion MRI Framework for Brain Microstructure and Connectivity Analyses with T1w-Free Anatomical Priors in Diffusion Space},
  author        = {Chengjin Li and Wenjun Ji and Wei Zhang and Xiaofan Wang and Xi Zhu and Yijie Li and Fan Zhang},
  year          = {2026},
  eprint        = {2612.32230},
  archivePrefix = {arXiv},
  primaryClass  = {eess.IV},
  doi           = {10.48550/arXiv.2612.32230},
  url           = {https://arxiv.org/abs/2612.32230}
}
```

---

## Relationship to SlicerDSpace & License

DSpace is derived from [SlicerDSpace](https://github.com/NeuroDMRI/SlicerDSpace) for researchers and HPC deployments that want the underlying algorithms, numerical accelerations, and cohort scheduler without installing 3D Slicer.

Source code is released under the **BSD 3-Clause License** ([`LICENSE.txt`](LICENSE.txt)). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/provenance.json`](licenses/provenance.json) for bundled third-party components and licenses.
