# ResNet-50 GPU Inference Optimization

An experimental project exploring GPU inference optimization for ResNet-50 with PyTorch, `torch.compile`, Triton, and custom CUDA C++ kernels.

The goal is to understand how precision, memory layout, compiler optimizations, and custom GPU kernels affect inference latency, throughput, and memory use on an NVIDIA GPU.

> **Status:** Ongoing. Baseline optimization and custom-kernel experiments are complete; full-model custom-kernel integration and further profiling remain in progress.

## Dataset and Checkpoint Provisioning

Dataset layout, extraction, checkpoint location and training reproduction are documented in [`DATASET_CHECKPOINT.md`](DATASET_CHECKPOINT.md). The exact upstream download URL and redistribution/license terms remain to be confirmed before publication.

## Hardware and Software

| Component | Configuration |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| Architecture | Blackwell, compute capability 12.0 |
| GPU memory | 8 GB |
| CUDA Toolkit | 13.2 |
| PyTorch | 2.15.0 |
| Python | 3.11 |
| GPU programming | CUDA C++, Triton |

## Model and Dataset

- **Architecture:** ResNet-50
- **Dataset:** Intel Image Classification
- **Input resolution:** 224 × 224
- **Classes:** 6
- **Training:** Transfer learning; first train the classification head with the backbone frozen, then fine-tune layer4 and the classification head.

| Metric | Accuracy |
| --- | ---: |
| Validation | 93.52% |
| Test | 92.93% |

The trained checkpoint is used consistently for inference experiments.

## Optimization Experiments

### FP16 Inference

FP32 and FP16 inference were compared using automatic mixed precision. At batch size 16, the baseline run showed approximately 2× the throughput with FP16.

### Channels-Last Memory Format

Channels-last was tested as an alternative to the default NCHW memory format. At batch size 16:

| Metric | NCHW | Channels last |
| --- | ---: | ---: |
| Average latency | 24.53 ms | 19.80 ms |
| Throughput | 652.34 img/s | 807.95 img/s |
| Peak memory | 284.45 MB | 271.73 MB |

Channels-last improved measured throughput by approximately 24% in this run.

### `torch.compile`

Eager and compiled inference were compared using FP16 and channels-last. Latest measured results:

| Metric | Eager | Compiled |
| --- | ---: | ---: |
| Average latency | 22.24 ms | 16.83 ms |
| Median latency | 21.16 ms | 15.97 ms |
| P95 latency | 28.71 ms | 21.42 ms |
| Throughput | 719.34 img/s | 950.74 img/s |
| Peak memory | 273.36 MB | 248.89 MB |

Compilation improved measured throughput by approximately 32% in this run. Compilation warmup is excluded from steady-state measurements.

### GPU Profiling

PyTorch Profiler was used to inspect CUDA operator execution. In the compiled-model profiling run, convolution accounted for approximately 82.6% of attributed CUDA self time. This motivated investigating custom kernels while prioritizing operations with a meaningful share of runtime.

### Triton Residual Add + ReLU

A custom Triton kernel implements the residual operation

`Y = max(A + B, 0)`

using masked loads and stores for the tested channels-last FP16 tensors. The isolated benchmark compares PyTorch eager, PyTorch compiled, and Triton. Triton marginally outperformed compiled PyTorch by approximately 1–5.5%, depending on tensor shape. The differences are small and need repeated measurements before drawing a firm conclusion.

### CUDA C++ Residual Add + ReLU

Two CUDA implementations are included:

- **Scalar CUDA:** processes one FP16 element per thread using half-precision addition and ReLU.
- **Half2 CUDA:** processes two FP16 elements per thread using packed `half2` arithmetic. It handles odd-sized tensors with a tail kernel and falls back to scalar execution for unaligned pointers.

Both implementations passed exact correctness checks on four ResNet residual tensor shapes, an odd-sized input, and an unaligned input view. In the isolated kernel benchmark, Half2 was approximately 1.38–1.89× faster than scalar CUDA across the tested shapes.

Half2 did not outperform Triton or compiled PyTorch in the unified comparison. Neither custom CUDA implementation has demonstrated an end-to-end ResNet inference improvement yet.

## Benchmarking Methodology

- CUDA Graph benchmarking is used for small GPU operations.
- Benchmarks warm up before collecting measurements.
- The unified residual benchmark uses repeated measurements and reports median latency.
- Isolated operator comparisons use preallocated outputs, identical input shapes, FP16 precision, and channels-last layout.
- Custom-kernel outputs are checked against PyTorch reference results.
- Full-model benchmarks measure steady-state model inference, not end-to-end application latency including image decoding and preprocessing.

Results can vary with GPU clocks, temperature, background activity, and runtime conditions. Compare results collected under similar conditions.

## Repository Structure

```text
ResNet-50/
├── data/
│   ├── seg_pred/
│   ├── seg_test/
│   └── seg_train/
├── results/
│   ├── best_model.pth
│   ├── baseline.csv
│   ├── layout_comparison.csv
│   ├── profile.json
│   └── profile_compiled.json
├── src/
│   ├── benchmarking/
│   │   ├── benchmark.py
│   │   ├── benchmark_compile.py
│   │   ├── benchmark_layout.py
│   │   ├── benchmark_residual_cuda.py
│   │   ├── benchmark_residual_cuda_v2.py
│   │   ├── benchmark_residual_triton.py
│   │   ├── check_compile_correctness.py
│   │   ├── profile_compiled.py
│   │   ├── profiler.py
│   │   └── test_residual_cuda.py
│   ├── cuda/
│   │   ├── residual_relu.cpp
│   │   └── residual_relu.cu
│   ├── kernels/
│   ├── models/
│   │   └── resnet.py
│   ├── training/
│   │   ├── evaluate.py
│   │   └── train.py
│   └── data.py
├── check_data.py
├── check_gpu.py
└── README.md
```

## Running the Benchmarks

The commands below assume a compatible NVIDIA driver, CUDA-enabled PyTorch, CUDA Toolkit, and C++ build toolchain are installed. Set the CUDA Toolkit environment (adjust the path if needed):

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
```

Run the inference benchmark:

```bash
uv run python -m src.benchmarking.benchmark
```

Run the compilation benchmark:

```bash
uv run python -m src.benchmarking.benchmark_compile
```

Run CUDA correctness tests:

```bash
TORCH_CUDA_ARCH_LIST="12.0" uv run python -m src.benchmarking.test_residual_cuda
```

Run the unified residual-kernel benchmark:

```bash
TORCH_CUDA_ARCH_LIST="12.0" uv run python -m src.benchmarking.benchmark_residual_triton
```

The current checkout includes `uv.lock` but not `pyproject.toml`, so `uv sync` cannot provision dependencies from this repository yet. The `uv run` examples require the needed packages to already be available in the active environment.

## Current Findings

1. FP16 provides substantial throughput improvements over FP32 in the tested setup.
2. Channels-last improves inference performance on the tested GPU.
3. `torch.compile` provides a measurable full-model inference improvement.
4. Convolution remains the dominant operation in the compiled-model profile.
5. Triton and compiled PyTorch perform similarly on the tested residual operation.
6. Half2 improves over scalar CUDA, but does not beat the optimized alternatives in the unified comparison.

## Future Work

- Investigate convolution performance and algorithm selection.
- Profile memory traffic and GPU utilization.
- Explore custom CUDA/Triton kernels for operations that are significant bottlenecks.
- Integrate promising optimizations into the ResNet execution path.
- Measure end-to-end model latency and throughput after integration.
- Evaluate performance across batch sizes and precision configurations.

---

**Focus:** GPU performance engineering, CUDA kernel development, compiler optimization, memory layouts, and reproducible benchmarking.