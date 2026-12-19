# Final ResNet-50 Benchmark Report

## Environment

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- Compute capability: 12.0; SMs: 20
- NVIDIA driver: 595.99.02
- CUDA runtime: 13.2
- cuDNN: 92600
- PyTorch: 2.15.0+cu132
- Checkpoint: `results/best_model.pth`

## Methodology

- Five independent runs, 30 warmup forwards, and 100 CUDA Graph replay measurements per run.
- The same seeded validation-image prefixes are used for each batch size.
- Compilation, warmup, and graph capture are excluded from timed replay results.
- All memory peaks are reset after warmup and collected after graph capture/replay.
- cuDNN benchmark mode is disabled for the consolidated matrix.
- Experimental CUDA/Triton residual kernels are excluded.

## Results

| Configuration | Batch | Mean ms | Median ms | P95 ms | Images/s | Latency speedup | Throughput speedup | Allocated MiB | Reserved MiB | Validation accuracy | Baseline agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32_eager_nchw | 1 | 11.589 | 10.984 | 15.415 | 86.3 | 1.00x | 1.00x | 151.9 | 200.0 | 93.552% | 100.00% |
| fp32_eager_nchw | 8 | 31.489 | 31.404 | 36.517 | 254.1 | 1.00x | 1.00x | 194.3 | 284.0 | 93.552% | 100.00% |
| fp32_eager_nchw | 16 | 60.578 | 59.942 | 69.370 | 264.1 | 1.00x | 1.00x | 260.4 | 382.0 | 93.552% | 100.00% |
| fp32_eager_nchw | 32 | 136.265 | 135.779 | 143.255 | 234.8 | 1.00x | 1.00x | 426.8 | 532.0 | 93.552% | 100.00% |
| fp16_eager_nchw | 1 | 2.444 | 2.258 | 3.053 | 409.1 | 4.74x | 4.74x | 101.0 | 144.0 | 93.516% | 99.96% |
| fp16_eager_nchw | 8 | 11.376 | 10.846 | 15.068 | 703.2 | 2.77x | 2.77x | 141.9 | 190.0 | 93.516% | 99.96% |
| fp16_eager_nchw | 16 | 24.085 | 23.081 | 30.685 | 664.3 | 2.52x | 2.52x | 191.1 | 298.0 | 93.516% | 99.96% |
| fp16_eager_nchw | 32 | 54.430 | 54.509 | 59.125 | 587.9 | 2.50x | 2.50x | 293.9 | 468.0 | 93.516% | 99.96% |
| fp16_eager_channels_last | 1 | 1.982 | 1.799 | 2.473 | 504.6 | 5.85x | 5.85x | 99.8 | 146.0 | 93.516% | 99.96% |
| fp16_eager_channels_last | 8 | 8.612 | 8.179 | 11.220 | 929.0 | 3.66x | 3.66x | 137.9 | 174.8 | 93.516% | 99.96% |
| fp16_eager_channels_last | 16 | 19.064 | 18.696 | 22.760 | 839.3 | 3.18x | 3.18x | 182.3 | 240.0 | 93.516% | 99.96% |
| fp16_eager_channels_last | 32 | 42.319 | 40.803 | 50.725 | 756.2 | 3.22x | 3.22x | 274.1 | 316.0 | 93.516% | 99.96% |
| fp16_compiled_nchw | 1 | 1.586 | 1.471 | 1.908 | 630.6 | 7.31x | 7.31x | 96.3 | 150.4 | 93.516% | 99.96% |
| fp16_compiled_nchw | 8 | 6.639 | 6.507 | 7.648 | 1204.9 | 4.74x | 4.74x | 122.2 | 165.2 | 93.516% | 99.96% |
| fp16_compiled_nchw | 16 | 14.425 | 14.269 | 15.902 | 1109.2 | 4.20x | 4.20x | 154.4 | 203.6 | 93.516% | 99.96% |
| fp16_compiled_nchw | 32 | 30.518 | 29.920 | 35.603 | 1048.6 | 4.47x | 4.47x | 220.7 | 310.0 | 93.516% | 99.96% |
| fp16_compiled_channels_last | 1 | 1.503 | 1.416 | 2.052 | 665.3 | 7.71x | 7.71x | 99.8 | 148.4 | 93.516% | 99.96% |
| fp16_compiled_channels_last | 8 | 6.600 | 6.199 | 8.760 | 1212.1 | 4.77x | 4.77x | 125.7 | 161.6 | 93.516% | 99.96% |
| fp16_compiled_channels_last | 16 | 15.401 | 15.041 | 18.951 | 1038.9 | 3.93x | 3.93x | 157.9 | 215.2 | 93.516% | 99.96% |
| fp16_compiled_channels_last | 32 | 30.611 | 30.040 | 34.960 | 1045.4 | 4.45x | 4.45x | 224.2 | 316.0 | 93.516% | 99.96% |

## Reproduction

Run `python -m src.benchmarking.final_benchmark`.
Raw graph replay measurements are in `results/final_benchmark_raw.csv`; aggregated batch/configuration results are in `results/final_benchmark_summary.csv`.
