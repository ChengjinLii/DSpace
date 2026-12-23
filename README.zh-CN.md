<div align="center">

# DSpace（独立原生 Python 版）

**完全脱离 3D Slicer 的扩散磁共振（dMRI）算法、性能优化与并行队列调度套件**

[English](README.md) | [简体中文](README.zh-CN.md) | [预印本 (arXiv)](https://arxiv.org/abs/2612.32230) | [第三方声明](THIRD_PARTY_NOTICES.md) | [引用方式](#引用)

</div>

---

## 简介

**DSpace** 将 [SlicerDSpace](https://github.com/NeuroDMRI/SlicerDSpace) 中沉淀的所有扩散磁共振（dMRI）算法、数值与 GPU 性能优化、硬件自适应策略以及多被试并行队列调度框架，**完整剥离 3D Slicer 平台依赖**后整理为独立原生 Python 仓库。

所有核心模块均可直接在标准 Python 环境（Linux 服务器、HPC 集群、macOS Apple Silicon、Windows 工作站）运行，**零 3D Slicer 依赖**：

- 不依赖 `slicer`、`qt`、`PythonSlicer`、`vtkMRML*` 或 `xvfb-run`
- 不依赖 `DWIToDTIEstimation`、`DiffusionTensorScalarMeasurements`、`libteem`、`BRAINSFit`、`ResampleScalarVectorDWIVolume` 或 `DWIConvert`
- 与原 Slicer 版保持机器精度级数值一致，并完整保留全部算法加速与自适应并行调度能力。

---

## 去 Slicer 解耦架构

原有依赖 3D Slicer 的核心环节已全部替换为纯 Python 高性能实现并通过数值一致性验证：

| 原 3D Slicer 依赖 | DSpace 独立纯 Python 替代实现 | 验证精度 |
| --- | --- | --- |
| `DWIToDTIEstimation` / `libteem` / `vtkDiffusionTensorMathematics` | [`shared/dti_estimator.py`](shared/dti_estimator.py) — 向量化多线程 LS / 迭代重加权 WLS DTI + 19 种标量图（`FixNegativeEigenvalues` 语义）+ DEC 彩图 + NRRD/NIfTI 读写 | 与 Teem 1.12 最大张量误差 `~1e-17` |
| `BRAINSFit` & `ResampleScalarVectorDWIVolume` | [`shared/itk_registration.py`](shared/itk_registration.py) — SimpleITK 两阶段多分辨率 Rigid → Affine Mattes 互信息配准（输出 `.tfm`）、逆变换、线性/最近邻重采样及 `.mgz` 透明桥接 | RAS↔LPS 与 `.tfm` 格式完全一致 |
| 无头 `Slicer --no-main-window` + `xvfb-run`（WMA 纤维束变换固化） | [`scripts/run_wma_harden_transform.py`](scripts/run_wma_harden_transform.py) — 向量化 SimpleITK + VTK 多边形纤维束变换固化（正/逆变换、线性快速路径 + 非线性高斯-牛顿回退） | 与 MRML `TransformToWorld` 误差 `1.4e-14 mm` |
| `DWIConvert`（NRRD ↔ NIfTI + FSL bval/bvec） | [`shared/input_import.py`](shared/input_import.py)（`python_nrrd`）与 [`tractography/ukf.py`](tractography/ukf.py)（`write_lossless_ukf_nrrd`）— 精确保持斜扫梯度坐标系 | 斜扫梯度角误差 `<0.01°` |
| `shared/result_scene.py`（MRML 场景指纹 / 颜色表） | [`shared/qc_utils.py`](shared/qc_utils.py) — 纯 Python FreeSurfer LUT 与产物指纹校验 | 零 MRML 依赖 |

---

## 包含的算法与性能优化

### 1. 预处理与脑掩膜
- **DIPY 去噪与去振铃加速**（[`preprocessing/dipy_accel.py`](preprocessing/dipy_accel.py)、[`preprocessing/pipeline.py`](preprocessing/pipeline.py)）：分块并行 MP-PCA 与 Gibbs 去振铃，带显式内存上界控制。
- **Eddy / Topup 运行时**（[`preprocessing/fsl_runtime.py`](preprocessing/fsl_runtime.py)）：FSL / MRtrix3 桥接、相位编码校验与线程预算管理。
- **原生 PyTorch PNL CNN 脑掩膜**（[`shared/pnl_mask_native.py`](shared/pnl_mask_native.py)、[`shared/pnl_cnn/`](shared/pnl_cnn/)）：基于 SimpleITK + PyTorch 的三正交面推理（支持 CUDA / MPS / CPU），无需 TensorFlow/Keras 或 Slicer。

### 2. 无 T1 解剖重建（仅基于 dMRI）
- **DDSeg**（[`anatomy/segmentation/`](anatomy/segmentation/)）：扩散 MRI 组织分割（WM / GM / CSF），全面切换至纯 Python DTI 与 SimpleITK 配准。
- **DDParcel**（[`anatomy/parcellation/`](anatomy/parcellation/)）：基于 dMRI 的 101 区解剖脑分区。
- **DDSurfer + C++ OpenMP 表面精修**（[`anatomy/surface/`](anatomy/surface/)）：双流深度皮层表面重建、跨平台 C++ OpenMP [`surface_refine.cpp`](anatomy/surface/ddsurfer_backend/inference/surface_refine.cpp) 加速库及并行 DAG 皮层形态学后处理（[`anatomy/surface/postprocess_release.py`](anatomy/surface/postprocess_release.py)）。

### 3. 微结构建模与并行求解器
- **向量化 DTI（LS / WLS）**（[`shared/dti_estimator.py`](shared/dti_estimator.py)）：分块 BLAS/NumPy 拟合，一次生成 19 种标量与 DEC 图。
- **自由水成像加速（Free Water WLS）**（[`microstructure/freewater_wls.py`](microstructure/freewater_wls.py)）：以 C-order 列缩放消除巨型对角权重矩阵物化，支持 serial / joblib / dask / ray 调度。
- **间质自由水（iFW）**（[`microstructure/ifw.py`](microstructure/ifw.py)）：支持 T2 校正的自由水估计。
- **NODDI 加速**（[`microstructure/noddi_accel.py`](microstructure/noddi_accel.py)）：AMICO 核缓存与稀疏求解加速。
- **分块并行 DKI 与纯 Python MK-Curve**（[`microstructure/dki.py`](microstructure/dki.py)、[`microstructure/mkcurve.py`](microstructure/mkcurve.py)）：稠密向量化峰度指标计算、QR 分解加速的纯 Python MK-Curve 动态分块并行求解（无需 MATLAB，同时保留可选 MATLAB 桥接）。
- **多模型并行计算工作器**（[`microstructure/compute_worker.py`](microstructure/compute_worker.py)）：独立微结构模型并发执行，并对每个子进程严格限制 BLAS/OpenMP 线程数防止超订。

### 4. 纤维追踪、白质束分割与连接组
- **全脑与 ROI 纤维追踪**（[`tractography/csd.py`](tractography/csd.py)、[`tractography/dti.py`](tractography/dti.py)、[`tractography/saf.py`](tractography/saf.py)、[`tractography/ukf.py`](tractography/ukf.py)、[`shared/roi_tracking.py`](shared/roi_tracking.py)）：MRtrix3 CSD + ACT + SIFT2、DIPY 确定性 DTI、浅层白质（SAF）及独立 UKFTractography（纯 Python 无损 NRRD 生成）。
- **白质束分割加速**：
  - **WMQL / TractQuerier 加速**（[`tractography/wmql_accel.py`](tractography/wmql_accel.py)）
  - **TractCloud GPU 与批量推理加速**（[`tractography/tractcloud.py`](tractography/tractcloud.py)）
  - **WhiteMatterAnalysis (WMA) 原生优化**（[`tractography/wma.py`](tractography/wma.py)、[`tractography/wma_preprocessing.py`](tractography/wma_preprocessing.py)、[`tractography/wma_transform.py`](tractography/wma_transform.py)、[`tractography/wma_fibers.py`](tractography/wma_fibers.py)）：批量纤维长度过滤、向量化 `vtkTransform` 点变换、有界批量 `FiberArray` 转换、图谱配准缓存及纯 Python SimpleITK+VTK 变换固化。
- **结构连接组与脑区定量分析**（[`connectome/pipeline.py`](connectome/pipeline.py)、[`shared/region_analysis.py`](shared/region_analysis.py)）。

### 5. 多被试并行队列调度与硬件自适应
- **自适应资源感知队列调度器**（[`scripts/run_batch_pipeline.py`](scripts/run_batch_pipeline.py)、[`shared/cohort_schedule.py`](shared/cohort_schedule.py)、[`shared/cohort_planning.py`](shared/cohort_planning.py)）：
  - CPU 优先公平回填调度（`--scheduler adaptive`）与首次适应资源准入（`--scheduler resources`）
  - 跨被试联合管控 CPU 线程、内存（GiB）、I/O 槽位与 GPU 槽位
  - 基于历史运行遥测（`resource_history.json`）动态校准资源估算，支持 8–16 GiB 机器的 `--low-memory` 模式
  - 内置首次微基准自动调优（`--autotune`，[`scripts/autotune_batch.py`](scripts/autotune_batch.py)）
- **硬件自适应与并发安全**（[`shared/hardware_adapt.py`](shared/hardware_adapt.py)、[`shared/compute_schedule.py`](shared/compute_schedule.py)）：自动感知 CPU / NUMA / cgroup / 显存、防止 BLAS/OpenMP 线程风暴、自动设备选择（CUDA / MPS / CPU）、原子化产物落盘（[`shared/product_staging.py`](shared/product_staging.py)）以及跨进程工作区/缓存锁（[`shared/workspace_lock.py`](shared/workspace_lock.py)、[`shared/cache_lock.py`](shared/cache_lock.py)）。

---

## 安装

需要 Python 3.10 及以上版本。

```bash
git clone https://github.com/ChengjinLii/DSpace.git
cd DSpace

# 核心独立安装（DTI、自由水、DKI/MK-Curve、SimpleITK 配准、VTK 固化、并行调度）
pip install -e .

# 可选：深度学习模块（DDSeg、DDParcel、DDSurfer、PNL CNN、TractCloud）
# 若使用 GPU，请先按平台安装对应 CUDA/MPS 版本的 PyTorch
pip install -e ".[dl]"

# 可选：NODDI（AMICO）与测试工具
pip install -e ".[noddi,dev]"
```

下载预训练深度学习模型权重（运行 DDSeg / DDParcel / DDSurfer / PNL CNN 时需要）：

```bash
dspace-download-models --profile core --asset-root /path/to/dspace_models
```

检查当前原生 Python 运行环境：

```bash
dspace-check-env
```

---

## 快速使用

### 单被试运行（`dspace` 或 `run_subject_pipeline.py`）

```bash
# 仅规划不执行（Dry-run）
dspace --subject-root /data/sub-01 --targets microstructure --microstructure-stages dti,freewater,dki --plan

# 纯 Python 运行微结构全套模型（DTI + Free Water + DKI/MK-Curve）
dspace --subject-root /data/sub-01 \
  --targets microstructure \
  --microstructure-stages dti,freewater,dki \
  --dki-fit-method MKCURVE \
  --brain-mask-backend provided \
  --execute

# 运行完整流程（解剖 + 微结构 + 追踪 + 白质束 + 连接组）
dspace --subject-root /data/sub-01 \
  --all \
  --model-assets-dir /path/to/dspace_models \
  --execute
```

### 多被试自适应并行批处理（`dspace-batch` 或 `scripts/run_batch_pipeline.py`）

```bash
# 自适应公平回填资源调度（自动管理 CPU/RAM/GPU 预算）
dspace-batch \
  --batch-root /data/cohort \
  --output-root /data/cohort_outputs \
  --scheduler adaptive \
  --resource-budget 80% \
  --execute \
  --targets microstructure \
  --microstructure-stages dti,freewater,dki

# 开启首次自动线程/分块微基准标定（--autotune）
dspace-batch \
  --batch-root /data/cohort \
  --output-root /data/cohort_outputs \
  --scheduler adaptive \
  --autotune \
  --execute \
  --targets microstructure --microstructure-stages dti,dki
```

---

## 验证测试

运行完整独立验证测试（包含全仓零 Slicer AST 静态审计、DTI 数值精度、SimpleITK 配准与 `.mgz` 重采样、VTK 变换固化、斜扫 NRRD 导入、自适应队列调度，以及端到端单被试与批处理流水线实跑）：

```bash
pytest -v tests/
```

---

## 引用

若在研究中使用了 DSpace，请先引用 SlicerDSpace 预印本论文（[arXiv:2612.32230](https://arxiv.org/abs/2612.32230)，[DOI: 10.48550/arXiv.2612.32230](https://doi.org/10.48550/arXiv.2612.32230)；结构化元数据见 [`CITATION.cff`](CITATION.cff)），并同时引用分析中实际使用的组件方法（[DDSurfer](https://doi.org/10.1002/advs.76596)、[DDSeg](https://doi.org/10.1016/j.neuroimage.2021.117934)、[DDParcel](https://doi.org/10.1109/TMI.2023.3331691)）：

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

## 许可与致谢

本仓库提取自 [SlicerDSpace](https://github.com/NeuroDMRI/SlicerDSpace)，面向无需 3D Slicer 图形平台的科研脚本、服务器端部署与高性能计算（HPC）场景。

主体源码采用 **BSD 3-Clause** 开源许可（[`LICENSE.txt`](LICENSE.txt)）。第三方组件版权与来源清单请参见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 与 [`licenses/provenance.json`](licenses/provenance.json)。
