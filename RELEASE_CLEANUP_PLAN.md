# Release-Cleanup Plan

**Status:** Partially executed. Core repository cleanup and benchmark documentation updates have been completed. Profiling, convolution and backend experiment scripts have been moved into experiments/. The obsolete CUDA C++ file incorrectly named benchmark_residual_cuda.py was removed after confirming that the active CUDA benchmark uses src/cuda/residual_relu.cpp and src/cuda/residual_relu.cu. Historical benchmark evidence is preserved. Remaining release tasks are listed below.

## 1. Release Goals

The public repository should present:

1. A canonical, reproducible full-model benchmark.
2. A canonical independent raw-result validator.
3. Clear batch-scaling evidence.
4. Supporting profiling evidence with hardware-counter limitations stated.
5. Training/evaluation/model utilities and provisioning documentation.
6. CUDA/Triton residual-kernel work clearly labeled as experimental.
7. Archived historical benchmarks without treating them as canonical.

The proposed final workflow is:

- `src/benchmarking/final_benchmark.py`
- `src/benchmarking/validate_final_results.py`
- `src/benchmarking/benchmark_batch_scaling.py`
- `src/data.py`
- `src/models/resnet.py`
- `src/training/train.py`
- `src/training/evaluate.py`

## 2. File Classification Summary

## 2.1 Core Source Code

These files should remain in the main repository because they define dataset loading, model construction, training and evaluation.

| File | Recommendation | Reason |
|---|---|---|
| `src/data.py` | Keep in main repository | Canonical dataset and DataLoader implementation |
| `src/models/resnet.py` | Keep in main repository | Canonical ResNet-50 construction and six-class replacement |
| `src/training/train.py` | Keep in main repository | Reproduces the trained checkpoint |
| `src/training/evaluate.py` | Keep in main repository | Independent test-accuracy entry point |
| `check_data.py` | Keep at repository root | Public dataset sanity check; resolved convention is root-level for discoverability |
| `check_gpu.py` | Keep at repository root | Public GPU/environment sanity check; resolved convention is root-level for discoverability |
| `pyproject.toml` | Keep in main repository | Direct/runtime/build dependencies |
| `uv.lock` | Keep in main repository | Reproducible Python 3.11/CUDA dependency resolution |
| `README.md` | Keep in main repository | Public entry point; must be updated to canonical workflow |
| `DATASET_CHECKPOINT.md` | Keep in main repository | Verified dataset/checkpoint provisioning documentation |
| `REPOSITORY_AUDIT.md` | Keep, then optionally move to `docs/` | Historical/current repository audit |
| `LICENSE` | Missing; add before release | License is required for public redistribution |
| `.gitignore` | Keep in main repository | Enforces dataset/checkpoint/cache policy |

## 2.2 Final Reproducible Benchmark Scripts

| File | Recommendation | Reason |
|---|---|---|
| `src/benchmarking/final_benchmark.py` | Keep in main repository | Canonical five-configuration/four-batch benchmark |
| `src/benchmarking/validate_final_results.py` | Keep in main repository | Independent raw-to-summary validation |
| `src/benchmarking/benchmark_batch_scaling.py` | Keep in main repository | Supporting canonical batch-scaling trade-off benchmark |

These scripts are the benchmark-facing release workflow. They should share one documented methodology: fixed seeded/validation inputs, FP16 where specified, channels-last where specified, 30 warmup forwards, CUDA Graph replay, five independent runs and post-warmup memory-reset boundaries.

## 2.3 Profiling and Analysis Scripts

Move or keep under a clearly named `experiments/profiling/` directory. They are supporting evidence, not the headline benchmark unless a README explicitly presents them as such.

| File | Recommendation | Reason |
|---|---|---|
| `src/benchmarking/profiler.py` | Move to `experiments/profiling/profiler.py` together with profiling wrappers | General eager/compiled PyTorch profiler; no custom kernels |
| `src/benchmarking/profile_compiled.py` | Move to `experiments/profiling/profile_compiled.py` together with profiler utilities | Thin wrapper around `profiler.py` |
| `src/benchmarking/profile_convolutions.py` | Move to `experiments/profiling/profile_convolutions.py` | Focused compiled-convolution investigation |
| `src/benchmarking/analyze_gpu_bottlenecks.py` | Move into `experiments/profiling/` | Compiled bottleneck and utilization analysis |
| `src/benchmarking/analyze_inference_resources.py` | Move into `experiments/profiling/` | Earlier eager resource study |
| `src/benchmarking/benchmark_conv_shapes.py` | Move into `experiments/convolutions/` | Top-shape isolated comparison |
| `src/benchmarking/benchmark_conv_layer.py` | Move into `experiments/convolutions/` | Repeated `conv2` layer isolation |

`profiler.py` is the only profiling utility that can remain a general shared utility. The remaining profiling scripts should be explicitly labeled as experiments.

Final profiling utility location: `experiments/profiling/`. Keep `profiler.py`, `profile_compiled.py` and `profile_convolutions.py` together. `analyze_gpu_bottlenecks.py` and `analyze_inference_resources.py` should remain adjacent to them. Convolution microbenchmarks belong in `experiments/convolutions/`. These scripts are supporting evidence, not the headline benchmark unless the README explicitly presents them as such.

## 2.4 Experimental CUDA/Triton Implementations

These files must remain separate and must not be presented as proven full-model optimizations.

| File | Recommendation | Reason |
|---|---|---|
| `src/cuda/residual_relu.cpp` | **Manual move only** to `experiments/residual_kernels/src/cuda/residual_relu.cpp` | C++ PyBind/scalar/Half2 extension implementation; verify JIT source paths after moving |
| `src/cuda/residual_relu.cu` | **Manual move only** to `experiments/residual_kernels/src/cuda/residual_relu.cu` | CUDA residual add-ReLU kernels; verify CUDA include/source paths and extension build |
| `src/benchmarking/test_residual_cuda.py` | **Manual move only** to `experiments/residual_kernels/test_residual_cuda.py` | Verify C++ extension loader paths and CUDA architecture flags after moving |
| `src/benchmarking/benchmark_residual_cuda_v2.py` | **Manual move only** to `experiments/residual_kernels/benchmark_residual_cuda_v2.py` | Verify extension name, source paths and Triton import availability |
| `src/benchmarking/benchmark_residual_triton.py` | **Manual move only** to `experiments/residual_kernels/benchmark_residual_triton.py` | Verify root-path calculation, CUDA/JIT loader paths and Triton kernels |
| `src/benchmarking/benchmark_residual_cuda.py` | **Manual confirmation required** | Filename is `.py` but contents are CUDA C++; inspect whether it is legacy source, duplicate or intentionally archival before any move |
| `src/kernels/` | Keep empty or add `experiments/residual_kernels/` README | Avoid implying implemented kernels exist in an empty directory |

No custom CUDA/Triton implementation should be recommended as a final end-to-end configuration unless later measured end-to-end improvement is validated on the canonical benchmark.

## 2.5 Supporting and Obsolete Benchmarks

| File | Recommendation | Reason |
|---|---|---|
| `src/benchmarking/benchmark_compile.py` | Move source to `experiments/legacy/` | Replaced by `final_benchmark.py`; keep source and move `compile_benchmark_runs.csv`/`compile_benchmark_summary.csv` to `results/archive/legacy/` |
| `src/benchmarking/benchmark_full_cudnn.py` | Move source to `experiments/backend_options/` | cuDNN benchmark on/off experiment; preserve its raw/summary CSVs under `results/archive/backend_options/` |
| `src/benchmarking/benchmark_backend_options.py` | Move source to `experiments/backend_options/` | TF32/cuDNN/compile mode ablation; preserve `backend_options_benchmark.csv` under `results/archive/backend_options/` |
| `src/benchmarking/benchmark_layout.py` | Move source to `experiments/legacy/` | Older layout benchmark; preserve `layout_comparison.csv` under `results/archive/legacy/` |
| `src/benchmarking/benchmark.py` | Move source to `experiments/legacy/` | Older event-timing and batch-size benchmark; preserve `baseline.csv` under `results/archive/legacy/` |
| `src/benchmarking/check_compile_correctness.py` | Consolidate or archive as legacy | Contains duplicate validation logic and overlaps `regression_test_resnet.py` |
| `src/benchmarking/regression_test_resnet.py` | Move to `experiments/validation/` or keep as release regression test | Useful structured eager/compiled agreement test |

## 2.6 Generated Benchmark CSV, JSON and Markdown Files

### Canonical release artifacts

Keep as release artifacts unless repository size or policy requires Git LFS/external storage.

| Artifact | Recommendation |
|---|---|
| `results/final_benchmark_raw.csv` | Keep under `results/final/` |
| `results/final_benchmark_summary.csv` | Keep under `results/final/` |
| `results/final_benchmark_report.md` | Keep under `results/final/` |
| `results/final_benchmark_validation_report.md` | Keep under `results/final/` |
| `results/batch_scaling_raw.csv` | Keep under `results/batch_scaling/` |
| `results/batch_scaling_summary.csv` | Keep under `results/batch_scaling/` |
| `results/batch_scaling_report.md` | Keep under `results/batch_scaling/` |

### Supporting experimental artifacts

Keep as research evidence, but move under `results/experiments/` or `results/archive/`.

| Artifact family | Recommendation |
|---|---|
| `compile_benchmark_runs.csv`, `compile_benchmark_summary.csv` | Archive as supporting compile evidence |
| `full_cudnn_benchmark_runs.csv`, `full_cudnn_benchmark_summary.csv` | Archive under cuDNN experiments |
| `conv_shape_benchmark.csv` | Archive under convolution experiments |
| `conv_layer_benchmark_runs.csv`, `conv_layer_benchmark_summary.csv` | Archive under convolution experiments |
| `compiled_convolution_top10.csv` | Archive under convolution profiling |
| `backend_options_benchmark.csv` | Archive under backend options |
| `gpu_bottleneck_batch_metrics.csv`, `gpu_bottleneck_kernel_metrics.csv`, `gpu_bottleneck_latency_samples.csv`, `gpu_bottleneck_report.md` | Archive under profiling/bottleneck experiments |
| `inference_resource_batch_scaling.csv`, `inference_resource_report.md` | Archive under eager resource profiling |
| `profile_report.txt`, `profile_compiled_report.txt` | Archive under profiling |
| `profile.json`, `profile_compiled.json` | **Manual Git decision required:** these files are tracked and should be kept or `git rm --cached` only after deciding whether Chrome traces are release artifacts; `.gitignore` alone cannot untrack them |
| `resnet_regression_report.json`, `resnet_regression_summary.md` | Archive or retain as regression evidence |
| `baseline.csv`, `layout_comparison.csv` | Archive as legacy baseline evidence |

### Checkpoint and dataset

| Artifact | Recommendation |
|---|---|
| `results/best_model.pth` | Exclude from Git through `.gitignore`; keep locally or distribute via a separately documented verified source |
| `data/` | Exclude from Git through `.gitignore`; document source/license and layout |
| `notebooks/` | Empty or no notebooks found; keep only intentional committed notebooks; otherwise exclude/ignore generated notebook debris |

## 3. Temporary Files and Caches

The following should be excluded through `.gitignore` and removed from working-tree release packaging:

- `.venv/` — local environment; the existing environment should not be committed
- `__pycache__/` and `*.py[cod]`
- `.cache/`
- `build/`, `dist/`
- `*.so`, `*.o`
- `*.log`, `*.tmp`, `*.prof`
- `*.nsys-rep`, `*.ncu-rep`
- Large temporary profile exports unless intentionally stored
- Compiled JIT extension caches under cache directories

The current `.gitignore` already ignores virtual environments, Python caches, data, most checkpoints and native objects. It should continue excluding dataset/checkpoint contents and can explicitly ignore build/native/cache patterns as documented.

## 4. Duplicate Functionality

### 4.1 Full-model timing duplication

- `benchmark.py`
- `benchmark_layout.py`
- `benchmark_compile.py`
- `benchmark_full_cudnn.py`
- `benchmark_batch_scaling.py`
- `final_benchmark.py`

Canonical: `final_benchmark.py`.
Supporting: `benchmark_batch_scaling.py`.
Experiments: `benchmark_compile.py`, `benchmark_full_cudnn.py`, backend/layout and legacy scripts.

### 4.2 Convolution isolation duplication

- `benchmark_conv_shapes.py`
- `benchmark_conv_layer.py`

These share the same target layer and CUDA Graph model. They remain distinct only because one covers three shape groups and one covers all repeated `layer3.1–3.5.conv2` modules.

### 4.3 Profiling duplication

- `profiler.py`
- `profile_compiled.py`

Keep `profiler.py` as the utility. Archive or remove the thin wrapper after a README entry point exists.

- `analyze_inference_resources.py`
- `analyze_gpu_bottlenecks.py`

Archive eager and compiled variants separately; keep labels and methodology in result directories.

### 4.4 Regression correctness duplication

- `check_compile_correctness.py`
- `regression_test_resnet.py`
- `validate_final_results.py`

`validate_final_results.py` validates generated CSVs independently and should remain separate. `regression_test_resnet.py` is the preferred runtime regression script. `check_compile_correctness.py` should be archived or rewritten to remove its duplicated block and add result gates.

### 4.5 Residual kernel duplication

- `benchmark_residual_cuda_v2.py`
- `benchmark_residual_triton.py`
- `test_residual_cuda.py`
- `benchmark_residual_cuda.py`
- `src/cuda/residual_relu.cpp`
- `src/cuda/residual_relu.cu`

These belong together in `experiments/residual_kernels/`. One should be designated the correctness entry point and one the comparison entry point.

## 5. Dependency Classification

### Core Python dependencies

| Dependency | Role | Classification basis |
|---|---|---|
| PyTorch | Training, eager/compiled inference, CUDA Graph and Profiler | Directly imported throughout core and benchmark scripts |
| torchvision | ResNet-50 construction and dataset/ImageFolder loaders | Directly imported by model and data/training code |
| NumPy | Percentiles, mean/statistics and validation calculations | Used by final benchmark and many supporting scripts |
| Triton | Explicit residual Triton implementation and compiled PyTorch Inductor dependency | **Keep core for the present manifest.** Installed torch 2.15 declares `triton~=3.9.0` on Linux/Python 3.11, so removing it could remove a torch-managed component. It remains validated for the environment and should not be removed until a clean torch-only compile smoke test proves it unnecessary. |

### Optional Python dependencies

| Dependency | Used by | Recommendation |
|---|---|---|
| pandas | `benchmark.py` and `benchmark_layout.py` only | Legacy experiment extra; not core for final benchmark/validator |
| Ninja | PyTorch CUDA C++ JIT build helper | CUDA-build extra; not needed for pure-Python final workflows |
| setuptools | PyTorch extension build support | CUDA-build extra |

### External system tools, not Python dependencies

| Tool | Used by | Classification |
|---|---|---|
| CUDA Toolkit / nvcc | JIT compilation of `.cpp/.cu` residual extensions | Optional external experiment prerequisite |
| GNU/g++ | Native CUDA extension build support | Optional external system tool |
| nvidia-smi | GPU utilization sampling | Optional external runtime utility |
| Nsight Compute (`ncu`) | SM occupancy and DRAM-throughput counter analysis | Optional external profiler; permissions may block collection |

Triton's custom residual implementation is experimental, but Triton's package role in the installed torch environment is not merely experimental: it is declared by torch for Linux/Python 3.11. Therefore this plan does not recommend removing Triton or changing `pyproject.toml` or `uv.lock` in cleanup.

## 6. Proposed Final Directory Tree

```text
ResNet-50/
├── README.md
├── LICENSE                              # add before release; currently missing
├── CITATION.cff                         # add if maintainers want citation metadata
├── DATASET_CHECKPOINT.md
├── REPOSITORY_AUDIT.md
├── RELEASE_CLEANUP_PLAN.md
├── pyproject.toml
├── uv.lock
├── .gitignore
├── check_data.py                        # resolved convention: keep at root
├── check_gpu.py                         # resolved convention: keep at root
├── docs/
│   ├── benchmark-methodology.md
│   ├── environment.md
│   ├── profiling.md
│   └── results.md
├── src/
│   ├── data.py
│   ├── models/
│   │   └── resnet.py
│   ├── training/
│   │   ├── train.py
│   │   └── evaluate.py
│   └── benchmarking/
│       ├── final_benchmark.py
│       ├── validate_final_results.py
│       └── benchmark_batch_scaling.py
├── experiments/
│   ├── profiling/
│   │   ├── profiler.py
│   │   ├── profile_compiled.py
│   │   ├── profile_convolutions.py
│   │   ├── analyze_gpu_bottlenecks.py
│   │   └── analyze_inference_resources.py
│   ├── convolutions/
│   │   ├── benchmark_conv_shapes.py
│   │   └── benchmark_conv_layer.py
│   ├── backend_options/
│   │   ├── benchmark_backend_options.py
│   │   ├── benchmark_full_cudnn.py
│   │   └── regression_test_resnet.py
│   ├── legacy/
│   │   ├── benchmark.py
│   │   ├── benchmark_layout.py
│   │   ├── benchmark_compile.py
│   │   └── check_compile_correctness.py
│   └── residual_kernels/
│       ├── README.md
│       ├── src/cuda/residual_relu.cpp
│       ├── src/cuda/residual_relu.cu
│       ├── benchmark_residual_triton.py
│       ├── benchmark_residual_cuda_v2.py
│       ├── benchmark_residual_cuda.py
│       └── test_residual_cuda.py
├── results/
│   ├── final/
│   │   ├── final_benchmark_raw.csv
│   │   ├── final_benchmark_summary.csv
│   │   ├── final_benchmark_report.md
│   │   └── final_benchmark_validation_report.md
│   ├── batch_scaling/
│   │   ├── batch_scaling_raw.csv
│   │   ├── batch_scaling_summary.csv
│   │   └── batch_scaling_report.md
│   └── archive/
│       ├── compile/
│       ├── backend_options/
│       ├── convolutions/
│       ├── profiling/
│       └── legacy/
├── checkpoints/                      # Git-ignored; documented separately
├── data/                             # Git-ignored; documented separately
└── tests/
    ├── test_compile_correctness.py
    └── test_validate_final_results.py
```

This tree preserves all evidence while separating core release entry points from experiments and historical results.

## 7. Release-Curation Sequence

Before moving or renaming files, public release curation should:

1. Confirm dataset source/license and checkpoint redistribution terms.
2. Add a LICENSE and hardware/environment compatibility matrix.
3. Update README to identify `final_benchmark.py` and `validate_final_results.py` as canonical.
4. Move profile/convolution/backend scripts into `experiments/` directories. Residual CUDA/Triton files require a separate manual move, including source-path, import and JIT-loader verification; no residual file is an automatic move.
5. Move legacy and overlapping benchmark scripts under `experiments/legacy/` or an archive.
6. Keep final and batch-scaling raw/summary/reports in canonical `results/` sections.
7. Archive profiling, convolution, residual and backend evidence in `results/archive/`.
8. Exclude caches and `.venv` from release packaging; do not delete them or dataset/checkpoint evidence from the active workspace without separate confirmation.
9. Add tests for data/checkpoint path errors and independent result validation.
10. Add a public result interpretation page that does not mix old environment values with the final benchmark run.

The initial audit was read-only. Subsequent repository cleanup has executed some of the proposed actions. The current working tree and Git status are authoritative for completed moves, modifications and deletions. Remaining actions include residual-kernel organization, legacy artifact curation, dataset/checkpoint provenance verification, licensing and release documentation.

## Review Corrections Incorporated

The repository review found ten items that affect the cleanup plan:

1. **Residual source moves require manual verification:** `src/cuda/residual_relu.cpp`, `src/cuda/residual_relu.cu`, residual benchmark scripts and correctness scripts must be moved together, then imports and JIT source paths must be verified. No residual file is a safe automatic move.
2. **Profiling utilities should remain together:** keep `profiler.py`, `profile_compiled.py` and `profile_convolutions.py` together in `experiments/profiling/`; move `analyze_gpu_bottlenecks.py` and `analyze_inference_resources.py` with them.
3. **Separate legacy source scripts from result artifacts:** move legacy benchmark Python files under `experiments/legacy/`, while moving or retaining their CSV/JSON/Markdown/Text outputs under `results/archive/legacy/` or category-specific archive directories.
4. **Tracked profile JSON traces need a Git decision:** `profile.json` and `profile_compiled.json` are tracked. `.gitignore` cannot untrack them; keep or `git rm --cached` only after a manual release decision.
5. **Resolve utility location convention:** keep `check_data.py` and `check_gpu.py` at repository root. Their current paths are simple public entry points and require no move for this cleanup.
6. **Preserve evidence:** no benchmark raw CSV, summary CSV, report, checkpoint or dataset is a deletion candidate merely because it is older or duplicated. Preserve verification evidence and label superseded claims as historical.
7. **Dependency taxonomy:** NumPy is core; PyTorch/torchvision are core; pandas is legacy-only; Triton remains core for now because the installed torch package declares `triton~=3.9.0` on Linux/Python 3.11 and `torch.compile` uses Triton-backed Inductor components. CUDA Toolkit/nvcc/g++, nvidia-smi and Nsight Compute are external tools, not Python package dependencies.
8. **Environment separation:** canonical final reports are based on the Python 3.11/CUDA 13.2 environment. Older Python 3.14/CUDA 13.0/PyTorch 2.13-era measurements must remain explicitly historical and must not be merged into the canonical report.
9. **All root-level release files must appear in the proposed tree:** include `pyproject.toml`, `uv.lock`, `LICENSE`, `CITATION.cff` if added, and all other files in the current root.
10. **Document any manual steps required to restore or validate residual, profiling or legacy evidence.**
