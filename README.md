# ResNet-50 GPU Inference Optimization

An experimental GPU performance-engineering project investigating ResNet-50 inference optimization using PyTorch, `torch.compile`, Triton, and custom CUDA C++ kernels.

The objective is to measure how precision, memory layout, compiler optimization, and custom GPU kernels affect inference latency, throughput, memory consumption, and numerical correctness.

> **Status:** Core inference optimization and isolated custom-kernel experiments completed. Custom residual kernels were evaluated but not integrated because they did not demonstrate an end-to-end advantage over optimized PyTorch implementations.

## Dataset and Checkpoint

Dataset layout, extraction instructions, checkpoint location, and training reproduction are documented in [`DATASET_CHECKPOINT.md`](DATASET_CHECKPOINT.md).

The exact upstream dataset URL and redistribution/license terms remain unverified. Dataset and checkpoint files are therefore excluded from version control.

## Hardware and Software

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| Architecture | Blackwell, compute capability 12.0 |
| GPU memory | 8 GB |
| CUDA Toolkit | 13.2 |
| CUDA runtime | 13.2 |
| cuDNN | 92600 |
| PyTorch | 2.15.0+cu132 |
| Python | 3.11 |
| Triton | 3.9.0 |

## Model and Dataset

- **Architecture:** ResNet-50
- **Dataset:** Intel Image Classification
- **Input resolution:** 224 × 224
- **Classes:** 6
- **Training:** Transfer learning. The classification head is trained first with the backbone frozen, followed by fine-tuning of layer4 and the classification head.

| Metric | Accuracy |
|---|---:|
| Validation | 93.52% |
| Test | 92.93% |

The same trained checkpoint is used across the inference configurations.

## Full-Model Optimization Experiments

### Benchmark methodology

The canonical benchmark evaluates five configurations across batch sizes 1, 8, 16, and 32:

1. FP32 eager, NCHW
2. FP16 eager, NCHW
3. FP16 eager, channels-last
4. FP16 compiled, NCHW
5. FP16 compiled, channels-last

Each configuration uses five independent runs, 30 warmup forwards, and 100 CUDA Graph replay measurements per run. Compilation, warmup, and graph capture are excluded from timed replay measurements.

The benchmark uses the same checkpoint and seeded validation-image inputs across corresponding configurations.

### Final benchmark results

| Configuration | Batch | Mean latency (ms) | Throughput (img/s) |
|---|---:|---:|---:|
| FP32 eager NCHW | 1 | 11.589 | 86.3 |
| FP32 eager NCHW | 8 | 31.489 | 254.1 |
| FP32 eager NCHW | 16 | 60.578 | 264.1 |
| FP32 eager NCHW | 32 | 136.265 | 234.8 |
| FP16 eager NCHW | 1 | 2.444 | 409.1 |
| FP16 eager NCHW | 8 | 11.376 | 703.2 |
| FP16 eager NCHW | 16 | 24.085 | 664.3 |
| FP16 eager NCHW | 32 | 54.430 | 587.9 |
| FP16 eager channels-last | 1 | 1.982 | 504.6 |
| FP16 eager channels-last | 8 | 8.612 | 929.0 |
| FP16 eager channels-last | 16 | 19.064 | 839.3 |
| FP16 eager channels-last | 32 | 42.319 | 756.2 |
| FP16 compiled NCHW | 1 | 1.586 | 630.6 |
| FP16 compiled NCHW | 8 | 6.639 | 1204.9 |
| FP16 compiled NCHW | 16 | 14.425 | 1109.2 |
| FP16 compiled NCHW | 32 | 30.518 | 1048.6 |
| FP16 compiled channels-last | 1 | 1.503 | 665.3 |
| FP16 compiled channels-last | 8 | 6.600 | 1212.1 |
| FP16 compiled channels-last | 16 | 15.401 | 1038.9 |
| FP16 compiled channels-last | 32 | 30.611 | 1045.4 |

**Best measured throughput:** 1,212.1 images/s using FP16 compiled channels-last at batch size 8.

**Best measured batch-16 throughput:** 1,109.2 images/s using FP16 compiled NCHW.

Relative to FP32 eager NCHW at the same batch size, the best compiled configuration achieves approximately:

- Batch 1: 7.71× throughput
- Batch 8: 4.77× throughput
- Batch 16: 4.20× throughput
- Batch 32: 4.47× throughput

These are combined configuration speedups, not the isolated contribution of `torch.compile`.

### Numerical correctness

| Metric | FP32 baseline | FP16 configurations |
|---|---:|---:|
| Validation accuracy | 93.552% | 93.516% |
| Prediction agreement with FP32 | 100% | 99.96% |

The FP16 accuracy difference is 0.036 percentage points. All tested FP16 configurations pass the benchmark's accuracy-drop threshold of 0.2 percentage points and prediction-agreement threshold of 99.9%.

### Independent benchmark validation

[`final_benchmark_validation_report.md`](results/final_benchmark_validation_report.md) independently recalculates the summary metrics from the raw replay measurements.

- Raw observations validated: 10,000
- Configuration/batch combinations: 20
- Observations per combination: 500
- Inconsistencies: 0

The variability check is a run-level heuristic, not a formal statistical significance test.

### What the experiments showed

**FP16:** Substantially improves throughput over the FP32 eager baseline across all tested batch sizes.

**Channels-last:** Improves eager FP16 performance in this benchmark, but its advantage is not consistent after compilation. At batch sizes 16 and 32, compiled NCHW is slightly faster.

**torch.compile:** Improves full-model throughput compared with eager execution at matching precision and memory layout. The size of the improvement depends on batch size and layout.

**cuDNN algorithm selection:** Enabling `torch.backends.cudnn.benchmark` did not improve the measured full-model compiled inference performance in the tested configuration.

## GPU Profiling

PyTorch Profiler was used to inspect CUDA operator execution.

In the compiled-model profiling run, convolution accounted for approximately 82.6% of attributed CUDA self time. This indicated that convolution was the dominant operation in the profiled workload.

Custom residual kernels were investigated as a separate experiment, rather than assuming that optimizing a small operation would improve overall ResNet performance.

## Triton Residual Add + ReLU

A custom Triton kernel implements:

`Y = max(A + B, 0)`

The isolated benchmark compares:

- PyTorch eager
- PyTorch compiled
- Custom Triton

All implementations use preallocated outputs and matching FP16 channels-last tensors.

Triton and compiled PyTorch performed very similarly. The measured differences were small and shape-dependent, so the results do not establish a decisive Triton advantage.

## CUDA C++ Residual Add + ReLU

Two custom CUDA implementations were developed:

- **Scalar CUDA:** Processes one FP16 element per thread.
- **Half2 CUDA:** Processes two FP16 elements per thread using packed `half2` arithmetic, with handling for odd-sized tensors and unaligned pointers.

Both implementations passed exact correctness checks on four ResNet residual tensor shapes, an odd-sized input, and an unaligned input view.

In isolated benchmarks, Half2 was approximately 1.38–1.89× faster than scalar CUDA across the tested shapes.

However, Half2 did not outperform Triton or compiled PyTorch in the unified comparison. Neither custom CUDA implementation demonstrated an end-to-end ResNet inference improvement.

**Conclusion:** Custom kernel development is not automatically an optimization. The isolated speedup must be evaluated against the optimized framework implementation and its impact on the complete model.

## Repository Structure

```text
ResNet-50/
├── experiments/
│   ├── backend/
│   ├── convolution/
│   └── profiling/
├── results/
│   ├── historical/
│   ├── final_benchmark_raw.csv
│   ├── final_benchmark_summary.csv
│   ├── final_benchmark_report.md
│   └── final_benchmark_validation_report.md
├── src/
│   ├── benchmarking/
│   ├── cuda/
│   ├── models/
│   ├── training/
│   └── data.py
├── DATASET_CHECKPOINT.md
├── RELEASE_CLEANUP_PLAN.md
├── REPOSITORY_AUDIT.md
├── check_data.py
├── check_gpu.py
├── pyproject.toml
├── uv.lock
└── README.md
```

Dataset files, trained checkpoints, and generated native build artifacts are excluded from version control.

## Running the Benchmarks

The commands below assume a compatible NVIDIA driver, CUDA-enabled PyTorch, CUDA Toolkit, and C++ build toolchain.

Set the CUDA Toolkit environment:

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
```

Run the baseline inference benchmark:

```bash
uv run --active python -m src.benchmarking.benchmark
```

Run the compilation benchmark:

```bash
uv run --active python -m src.benchmarking.benchmark_compile
```

Run CUDA correctness tests:

```bash
TORCH_CUDA_ARCH_LIST="12.0" uv run --active python -m src.benchmarking.test_residual_cuda
```

Run the unified residual-kernel benchmark:

```bash
TORCH_CUDA_ARCH_LIST="12.0" uv run --active python -m src.benchmarking.benchmark_residual_triton
```

Run the canonical full-model benchmark:

```bash
uv run --active python -m src.benchmarking.final_benchmark
```

Independently validate the generated benchmark results:

```bash
uv run --active python -m src.benchmarking.validate_final_results
```

Run profiling experiments:

```bash
uv run --active python -m experiments.profiling.profile_compiled
uv run --active python -m experiments.profiling.profile_convolutions
uv run --active python -m experiments.profiling.analyze_gpu_bottlenecks
uv run --active python -m experiments.profiling.analyze_inference_resources
```

Dependencies are specified in `pyproject.toml` and `uv.lock`. Use Python 3.11 and a compatible CUDA environment.

## Current Findings

1. FP16 substantially improves inference throughput over the FP32 eager baseline.
2. `torch.compile` improves full-model inference performance.
3. Channels-last benefits eager inference, but its advantage is not consistent after compilation.
4. Convolution dominates the compiled-model profile.
5. Triton and compiled PyTorch perform similarly on the tested residual operation.
6. Half2 improves over scalar CUDA, but does not beat the optimized alternatives in the unified comparison.
7. Isolated custom-kernel improvements do not necessarily translate into end-to-end model improvements.

## Scope and Limitations

- Full-model measurements represent steady-state model inference, not end-to-end application latency including image decoding and preprocessing.
- Results are specific to the tested GPU, software stack, checkpoint, and input configurations.
- GPU clocks, temperature, and background activity can affect measurements.
- Dataset provenance and redistribution permissions still require confirmation.
- Custom residual kernels remain experimental and are not integrated into the ResNet execution path.

---

**Focus:** GPU performance engineering, CUDA kernel development, compiler optimization, memory layouts, and reproducible benchmarking.
