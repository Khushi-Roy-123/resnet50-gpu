# ResNet-50 GPU Inference Optimization Repository Audit

**Audit scope:** read-only structural review of the current repository on 2026-12-19.
**Audit status:** no source, dataset, checkpoint, benchmark, report, or configuration files were deleted or renamed.

## Provisioning update — 2026-12-19

- `pyproject.toml` and `uv.lock` now represent the Python 3.11 CUDA 13.2 working environment, but a hardware compatibility matrix should still be documented.
- The lock resolves direct and transitive packages; exact PyTorch/torchvision CUDA wheels are indexed explicitly.
- External packages required by scripts include PyTorch, torchvision, NumPy, pandas, Triton, CUDA compiler tools and nvidia-smi/Nsight Compute for optional hardware metrics.
- `DATASET_CHECKPOINT.md` records the current dataset layout and checkpoint SHA-256; upstream dataset URL/license and checkpoint redistribution terms remain to be confirmed.
- `src/data.py`, `src/training/evaluate.py` and `src/training/train.py` now provide clearer missing-directory/checkpoint behavior while preserving model/training logic.
- `.gitignore` now separates datasets/checkpoints/generated native/profiling artifacts from benchmark CSV and Markdown reports.

## 1. Executive Assessment

The repository demonstrates a coherent GPU inference optimization investigation: training, model loading, FP16/layout/compile benchmarks, profiling, convolution studies, residual kernels, and consolidated validation results are all present. The experimental engineering is more developed than the release/documentation layer.

It is not yet ready for a clean public release because:

- The README environment versions conflict with the actual measured environment.
- The dataset and trained checkpoint are external/untracked or ignored, so a fresh checkout cannot reproduce results from the repository alone.
- Several benchmark scripts overlap or use older timing and reporting methods.
- Some profiler scripts contain different warmup, input, layout, and compile assumptions.
- The CUDA/Triton residual work is valuable as an experiment but is not integrated or demonstrated to improve full-model inference.
- Generated caches and profiler traces are intermingled with source and report outputs.
- There is no license, CI workflow, test suite, contribution guide, or release-level data/checkpoint provenance documentation.

## 2. Current Directory Structure

```text
ResNet-50/
├── .git/
├── .gitignore
├── .venv/
├── README.md
├── uv.lock
├── REPOSITORY_AUDIT.md
├── check_data.py
├── check_gpu.py
├── data/
│   ├── seg_train/seg_train/{buildings,forest,glacier,mountain,sea,street}/
│   ├── seg_test/seg_test/{buildings,forest,glacier,mountain,sea,street}/
│   └── seg_pred/seg_pred/
├── notebooks/
├── results/
│   ├── best_model.pth                 # trained checkpoint, ignored by Git
│   ├── baseline.csv
│   ├── layout_comparison.csv
│   ├── profile.json
│   ├── profile_compiled.json
│   └── many newer benchmark/profiling CSV, JSON, Markdown and text reports
└── src/
    ├── data.py
    ├── models/resnet.py
    ├── training/train.py
    ├── training/evaluate.py
    ├── cuda/residual_relu.cpp
    ├── cuda/residual_relu.cu
    ├── kernels/
    └── benchmarking/
        ├── benchmark*.py
        ├── profile*.py
        ├── analyze*.py
        ├── check_compile_correctness.py
        ├── final_benchmark.py
        ├── validate_final_results.py
        └── test_residual_cuda.py
```

The `notebooks/` directory is present but contains no audited notebook files. `src/kernels/` is present but empty in the audited checkout.

## 3. Important File Inventory

### 3.1 Model and data

| File | Purpose | Important dependencies |
|---|---|---|
| `src/models/resnet.py` | Creates torchvision ResNet-50, freezes backbone parameters, replaces FC head for six classes | `torch`, `torchvision` |
| `src/data.py` | Builds train/validation/test ImageFolder loaders, split/augment/normalize images | `torch`, `torchvision`, dataset directories |
| `src/training/train.py` | Two-stage FP16 training; saves the best validation checkpoint | CUDA PyTorch, data loaders, model helper |
| `src/training/evaluate.py` | Simple FP16 test-set accuracy check | checkpoint, test loader, CUDA |
| `check_data.py` | Prints train/validation/test image counts and sample shapes | data loader |
| `check_gpu.py` | Prints PyTorch/CUDA/GPU availability | PyTorch/CUDA |

### 3.2 Final benchmark and validation workflow

| File | Purpose | Dependencies | Release status |
|---|---|---|---|
| `src/benchmarking/final_benchmark.py` | Consolidates five full-model configurations across batches 1/8/16/32, with accuracy and agreement checks | NumPy, checkpoint, data loader, PyTorch, CUDA Graph | **Necessary final reproduction script** |
| `src/benchmarking/validate_final_results.py` | Independently recalculates raw aggregates, speedups, variability and accuracy gates | NumPy, final raw/summary CSVs | **Necessary final validation script** |
| `src/benchmarking/benchmark_batch_scaling.py` | Compiled and selected eager batch-scaling trade-off benchmark | NumPy, checkpoint, data loader, CUDA Graph | Useful final scaling evidence |
| `src/benchmarking/benchmark_compile.py` | Five-run eager/compiled FP16/channels-last full-model comparison | NumPy, checkpoint, CUDA Graph | Superseded as final workflow but historically useful |
| `src/benchmarking/benchmark_full_cudnn.py` | Compiles FP16/channels-last full model with cuDNN benchmark disabled/enabled | NumPy, data loader, checkpoint, CUDA Graph | Useful cuDNN experiment |
| `src/benchmarking/regression_test_resnet.py` | One eager-vs-compiled FP16/channels-last correctness/regression test | NumPy, torchvision, test loader, checkpoint | Useful standalone regression check |

### 3.3 Profiling and convolution experiments

| File | Purpose | Dependencies | Classification |
|---|---|---|---|
| `experiments/profiling/profiler.py` | Shared eager/compiled PyTorch profiler with shapes, launch/Kernels and text report | PyTorch Profiler, checkpoint | General profiling utility |
| `experiments/profiling/profile_compiled.py` | Thin wrapper for compiled profiling | `profiler.py` | Experimental wrapper |
| `experiments/profiling/profile_convolutions.py` | Profiles compiled full model and exports top convolution groups to CSV | PyTorch Profiler, model helper | Investigation script; retain |
| `experiments/profiling/analyze_inference_resources.py` | Eager batch-scaling, utilization, memory and profiler launch analysis | nvidia-smi, PyTorch Profiler | Earlier eager resource experiment |
| `experiments/profiling/analyze_gpu_bottlenecks.py` | Compiled batch-scaling bottleneck analysis with counter-access handling | nvidia-smi, PyTorch Profiler, Nsight availability | Useful compiled bottleneck experiment |
| `src/benchmarking/benchmark_conv_shapes.py` | Three profiled convolution shapes across FP32/FP16/layout/compile | checkpoint-backed model, CUDA Graph | Convolution-isolation experiment |
| `src/benchmarking/benchmark_conv_layer.py` | Actual `layer3.1.conv2`–`layer3.5.conv2` isolated benchmark matrix | checkpoint-backed model, CUDA Graph | Convolution-isolation experiment |

### 3.4 Earlier baseline benchmarks

| File | Purpose | Why release status differs |
|---|---|---|
| `src/benchmarking/benchmark.py` | Batch-size/FP16 baseline with event timing | Older methodology; not CUDA Graph and no repeated-run statistics |
| `src/benchmarking/benchmark_layout.py` | NCHW vs channels-last full-model comparison | Older single-trial method; superseded by final benchmark |
| `src/benchmarking/benchmark_backend_options.py` | cuDNN benchmark, TF32 and compile-mode ablation | Useful experiment, but its baseline naming and exhaustive output are less final-facing |

### 3.5 Triton/CUDA extension experiments

| File | Purpose | Dependencies | Release status |
|---|---|---|---|
| `src/cuda/residual_relu.cpp` | PyBind input checks and dispatch for scalar/Half2 residual add-ReLU | PyTorch C++ headers, PyBind, CUDA | Experimental extension |
| `src/cuda/residual_relu.cu` | Scalar FP16 and packed FP16 Half2 residual kernels | CUDA 13 toolchain, PyTorch CUDA headers | Experimental extension |
| `src/benchmarking/test_residual_cuda.py` | Correctness tests for scalar/Half2, odd and unaligned tensors | JIT C++ extension, CUDA | Experimental correctness suite |
| `src/benchmarking/benchmark_residual_cuda_v2.py` | Isolated scalar/Half2 CUDA Graph benchmark | Triton testing, C++ extension | Experimental benchmark |
| `src/benchmarking/benchmark_residual_triton.py` | Unified residual eager/compile/Triton/CUDA comparison | Triton, CUDA C++ extension | Experimental benchmark |
| `src/benchmarking/benchmark_residual_cuda.py` | Legacy-named CUDA kernel source file located as `.py` | Invalid/dangerous as a Python module; contains only CUDA C++ | Obsolete/incorrectly named; isolate or rename if retained |

`src/kernels/` is empty and should not be documented as implemented kernel code.

## 4. Generated Reports and Artifacts

### 4.1 Final validated outputs

These are the primary public evidence:

- `results/final_benchmark_raw.csv`
- `results/final_benchmark_summary.csv`
- `results/final_benchmark_report.md`
- `results/final_benchmark_validation_report.md`
- `results/batch_scaling_raw.csv`
- `results/batch_scaling_summary.csv`
- `results/batch_scaling_report.md`

### 4.2 Supporting result families

- Compile comparison: `compile_benchmark_runs.csv`, `compile_benchmark_summary.csv`
- Full cuDNN: `full_cudnn_benchmark_runs.csv`, `full_cudnn_benchmark_summary.csv`
- Regression: `resnet_regression_report.json`, `resnet_regression_summary.md`
- Convolution isolation: `conv_shape_benchmark.csv`, `conv_layer_benchmark_runs.csv`, `conv_layer_benchmark_summary.csv`
- Convolution profiling: `compiled_convolution_top10.csv`, `profile_report.txt`, `profile_compiled_report.txt`
- GPU bottleneck: `gpu_bottleneck_batch_metrics.csv`, `gpu_bottleneck_kernel_metrics.csv`, `gpu_bottleneck_latency_samples.csv`, `gpu_bottleneck_report.md`
- Backend ablation: `backend_options_benchmark.csv`
- Resource scaling: `inference_resource_batch_scaling.csv`, `inference_resource_report.md`
- Legacy: `baseline.csv`, `layout_comparison.csv`, `profile.json`, `profile_compiled.json`

### 4.3 Artifact concerns

- Several reports contain environment/version inconsistencies or older measurements and should not be presented as one final result set.
- Chrome trace JSON files are large and less useful without a documented viewing/workflow procedure.
- Raw CSV files preserve experimental evidence and should be retained, but public README summaries should point to one canonical result set.
- `best_model.pth` is ignored and not tracked despite being central to every benchmark.
- `data/` is ignored and not tracked; public release must state dataset source, expected layout, preprocessing, and licensing.
- Python `__pycache__` directories exist and should be removed before release, even though `.gitignore` already ignores bytecode in most locations.

## 5. Reproducibility Audit

### 5.1 Environment mismatch

The README documents:

- CUDA Toolkit 13.2
- PyTorch 2.15.0
- Python 3.11

The audited environment measured:

- Python 3.14.6
- PyTorch 2.13.0+cu130
- torchvision 0.28.0+cu130
- Triton 3.7.1
- NumPy 2.5.2
- pandas 2.3.3
- CUDA runtime 13.0
- NVIDIA driver 595.99.02
- cuDNN 92000
- NVIDIA RTX 5050 Laptop GPU
- nvcc 13.2.86

The README and actual environment are not interchangeable. A public release needs a captured environment recipe that labels exact PyTorch/torchvision/Triton/CUDA/NVIDIA driver versions and does not mix CUDA runtime and toolkit versions casually.

### 5.2 Dependency reproducibility

- Dependency manifests exist as `pyproject.toml` and Python 3.11 `uv.lock`.
- External packages required by scripts include PyTorch, torchvision, NumPy, pandas, Triton, CUDA compiler tools and nvidia-smi/Nsight Compute for optional hardware metrics.
- The exact PyTorch/torchvision CUDA wheel index is pinned in `pyproject.toml` and hardware compatibility should be documented for release.
- The dataset and checkpoint provenance are documented in `DATASET_CHECKPOINT.md`; upstream URL/license confirmation remains outstanding.

### 5.3 Seed and input reproducibility

- `final_benchmark.py`, batch scaling and compile benchmarks use fixed seeds or fixed validation prefixes.
- `src/data.py` seeds the train/validation split with a fixed permutation, but training's train DataLoader uses `shuffle=True` without an explicit generator or worker seed.
- Training checkpoints can vary due to shuffled batches, nondeterministic kernels, and hardware/software differences.
- Some older scripts use `torch.randn` without a shared seed or fixed source prefix.
- CUDA clocks, thermals, background load and Nsight counter permissions are not controlled by any release script.
- `torch.compile` cache/recompile behavior may differ across PyTorch versions and repeated runs.

### 5.4 Timing methodology differences

Final scripts use CUDA Graph replay and 30 warmup forwards. Older scripts use standalone CUDA events or aggregate one-run means and cannot be treated as identical evidence. Memory peaks are also measured differently: some scripts include warmup/compilation/allocation effects, while the newer final scripts reset allocator peaks after warmup.

### 5.5 Checkpoint reproducibility

- `get_model()` downloads pretrained ImageNet weights unless a cache is available, because `weights=ResNet50_Weights.DEFAULT` is used.
- The later checkpoint load fully replaces model state. Pretrained download can still affect startup/network needs and is unnecessary once the state dict is loaded.
- `.gitignore` ignores `results/*.pth`, so the best checkpoint is not versioned.
- No checkpoint hash, creation date, source training run, or class mapping schema is documented.

### 5.6 Training reproducibility

- Stage 1 freezes all parameters and enables only `model.fc`; stage 2 enables `layer4` plus `model.fc`.
- `AdamW`, AMP GradScaler and fixed epoch counts are clear.
- No external seed, deterministic algorithm mode, `cudnn.deterministic`, worker seed or experiment log is recorded.
- The split uses 80% train and 20% validation from a fixed permutation, but the DataLoader's shuffled train order is not explicitly seeded.
- The checkpoint stores state dict, classes and validation accuracy only; it does not store optimizer state, epochs, hyperparameters or data split hash.

## 6. Duplicate or Obsolete Scripts

### 6.1 Duplicate or overlapping benchmarking

- `benchmark.py`, `benchmark_layout.py`, `benchmark_compile.py`, `benchmark_full_cudnn.py`, `benchmark_batch_scaling.py` and `final_benchmark.py` all overlap on full-model timing.
- `benchmark_compile.py` is a useful precursor but should not be advertised as the final benchmark.
- `benchmark_layout.py` and `benchmark.py` use older timing assumptions and fewer controls.
- `benchmark_backend_options.py` overlaps cuDNN/TF32/compile investigations and is experimental rather than final.

### 6.2 Duplicate convolution experiments

- `benchmark_conv_shapes.py` and `benchmark_conv_layer.py` overlap by profiling the same `layer3.1.conv2` shape.
- `benchmark_conv_shapes.py` is the three-shape microbenchmark; `benchmark_conv_layer.py` is the repeated layer-specific benchmark.
- Both can remain as research evidence if grouped under an `experiments/convolutions/` area.

### 6.3 Duplicate profiling

- `profiler.py` and `profile_compiled.py` duplicate wrapping behavior; `profiler.py` also supports compiled mode through `run_profile(compiled=True)`.
- `profile_convolutions.py` is the focused final convolution profiler.
- `analyze_inference_resources.py` is an eager resource study; `analyze_gpu_bottlenecks.py` is the compiled resource study.
- The compiled bottleneck script is more directly aligned with the final configuration.

### 6.4 Duplicate regression/checks

- `check_compile_correctness.py` and `regression_test_resnet.py` both compare eager/compiled outputs.
- `check_compile_correctness.py` is duplicated in the file: the same validation block appears twice.
- `regression_test_resnet.py` is more structured and does not require torch.compile correctness to be inferred from printed text.
- `validate_final_results.py` is the independent post-processing validator and should remain separate from execution benchmarks.

### 6.5 Experimental residual duplication

- `benchmark_residual_cuda_v2.py` and `benchmark_residual_triton.py` both compile/load the same CUDA extension name.
- `test_residual_cuda.py` is the correctness companion for that extension.
- `benchmark_residual_cuda.py` is named `.py` but contains CUDA C++ source. It is not a usable Python benchmark.
- The actual current CUDA implementation lives in `src/cuda/residual_relu.{cpp,cu}` and is unrelated to full-model benchmark finality.

## 7. Experimental Code That Must Remain Separate

The following should remain in an `experiments/` area rather than be presented as supported release configuration:

- Residual scalar CUDA kernel
- Residual Half2 CUDA kernel
- Triton residual add/ReLU kernel
- CUDA extension JIT build loaders
- Unified residual benchmark
- Backend options ablation (TF32, cuDNN benchmark, compile modes)
- Convolution shape benchmarks
- GPU bottleneck/occupancy experiments
- Nsight-dependent reports
- Legacy eager/layout/compile benchmark scripts

These experiments are not obsolete: they document investigation and kernel correctness. They are simply not part of the final full-model recommended configuration unless a later end-to-end benchmark demonstrates improvement.

No custom CUDA/Triton kernel should be recommended as a final end-to-end optimization based only on isolated operator timings.

## 8. Missing Documentation

A public release should add:

- License file and dataset/license attribution.
- A concise quick-start section for training and inference.
- Exact supported hardware, driver/CUDA/PyTorch matrix.
- A reproducible dependency manifest (`pyproject.toml` or `requirements.txt`).
- Dataset download/preparation instructions and directory contract.
- Checkpoint download or an instruction to regenerate with the documented training script.
- Checkpoint hash, class mapping and training metadata.
- Seed/determinism instructions.
- Canonical benchmark commands and result interpretation.
- A benchmark methodology document defining warmup, independent run, replay, P50/P95/P99 and memory boundaries.
- A hardware-variation note for Blackwell/RTX 5050-specific cuDNN behavior.
- Profiling limitations: Nsight counter permissions, nvidia-smi utilization as not physical bandwidth, profiler overlap semantics.
- Experiment status labels: final, supporting, historical.
- A directory README for `src/benchmarking/`, `src/cuda/`, `results/` and `data/`.
- `.gitignore` documentation for dataset/checkpoint/result policies.

## 9. Reproducibility and Release Risk Checklist

| Risk | Severity | Required action |
|---|---|---|
| Dependency manifest | Complete | Maintain `pyproject.toml` and `uv.lock`; verify hardware compatibility before release |
| `uv.lock` state | Complete | Keep lock synchronized and document the Python 3.11/CUDA environment used to generate it |
| Checkpoint untracked/ignored | High | Provide downloadable checkpoint instructions or regenerate script; provide verified SHA-256 and metadata |
| Dataset untracked/ignored | Critical | Confirm upstream source/license, then document preprocessing/download/setup and provide an acquisition script if redistribution permits |
| README environment mismatch | Medium | Keep README environment and exact commands synchronized with audited environment |
| Mixed benchmark methodologies | High | Retain legacy results as archives and identify one canonical benchmark |
| Repeated CUDA profile assumptions | Medium | Group by final/experimental status and document warmup/compile settings |
| Generated caches/traces | Medium | Remove caches; decide whether Chrome traces or JSON reports belong in release |
| No license/CI/tests | High | Add license, smoke tests, syntax checks and optional CUDA CI |

## 10. Recommended Final Repository Structure

```text
ResNet-50/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml                 # or pinned requirements + lock
├── uv.lock                       # complete lock with resolved packages
├── .gitignore
├── docs/
│   ├── training.md
│   ├── benchmark-methodology.md
│   ├── profiling.md
│   ├── environment.md
│   └── results.md
├── scripts/
│   ├── setup_data.py
│   ├── check_gpu.py
│   └── check_data.py
├── src/
│   ├── data.py
│   ├── models/resnet.py
│   ├── training/train.py
│   ├── training/evaluate.py
│   └── benchmarking/
│       ├── final_benchmark.py
│       ├── validate_final_results.py
│       ├── benchmark_batch_scaling.py
│       ├── benchmark_compile.py
│       ├── profiler.py
│       └── README.md
├── experiments/
│   ├── convolutions/
│   │   ├── benchmark_conv_shapes.py
│   │   └── benchmark_conv_layer.py
│   ├── profiling/
│   │   ├── profile_convolutions.py
│   │   ├── analyze_gpu_bottlenecks.py
│   │   └── analyze_inference_resources.py
│   ├── backend_options/
│   │   ├── benchmark_backend_options.py
│   │   └── benchmark_full_cudnn.py
│   └── residual_kernels/
│       ├── src/cuda/
│       ├── benchmark_residual_triton.py
│       ├── benchmark_residual_cuda_v2.py
│       └── test_residual_cuda.py
├── results/
│   ├── final/
│   │   ├── final_benchmark_raw.csv
│   │   ├── final_benchmark_summary.csv
│   │   ├── final_benchmark_report.md
│   │   └── final_benchmark_validation_report.md
│   ├── batch_scaling/
│   └── archive/
│       ├── legacy_baseline/
│       └── profiling/
├── data/                         # documented download contract, ideally Git-ignored
├── checkpoints/                  # documented checkpoint location/hash, ideally Git-ignored
└── tests/
    ├── test_compile_correctness.py
    └── test_validate_final_results.py
```

Do not move or delete files as part of this audit. The layout above is a future curation recommendation only.

## 11. Scripts Required to Reproduce the Final Results

The minimal public final workflow is:

1. `src/data.py` — validation/test dataset loading.
2. `src/models/resnet.py` — exact model construction and FC replacement.
3. `src/benchmarking/final_benchmark.py` — canonical five-config/four-batch benchmark.
4. `src/benchmarking/validate_final_results.py` — independent recalculation and gate validation.
5. `check_gpu.py` — optional environment capture.
6. `check_data.py` — optional dataset sanity check.
7. `results/best_model.pth` — required checkpoint, not currently tracked or reproducibly provisioned.

Supporting scripts for a final release:

- `src/benchmarking/benchmark_batch_scaling.py` — batch-size trade-off analysis.
- `src/training/evaluate.py` — independent validation/test accuracy.
- `src/training/train.py` — only for users who regenerate the checkpoint.

Profiling scripts are not required to reproduce the headline timing/accuracy result, but `profile_convolutions.py` and `profiler.py` are useful supporting evidence for optimization decisions.

## 12. Final Audit Conclusion

The repository contains enough evidence for a credible GPU inference optimization study, but a public release should clearly separate four groups:

1. **Canonical final benchmark and validator** — release-facing reproducibility.
2. **Training/evaluation/model utilities** — checkpoint and dataset provenance.
3. **Supporting profiling/batch/convolution experiments** — measured research, clearly labeled experimental.
4. **Triton/CUDA residual kernels** — preserve and document, but do not present as proven end-to-end full-model improvements.

The recommended next release step is dependency/checkpoint/dataset curation before file moves or cleanup. No source or result deletion is recommended by this audit; first establish the canonical evidence and environment recipe, then archive legacy files under explicit directories.
