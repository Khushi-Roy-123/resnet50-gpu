# Final ResNet-50 Benchmark Report

## Environment

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- Compute capability: 12.0; SMs: 20
- NVIDIA driver: 595.99.02
- CUDA runtime: 13.0
- cuDNN: 92000
- PyTorch: 2.13.0+cu130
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
| fp32_eager_nchw | 1 | 10.384 | 9.978 | 13.699 | 96.3 | 1.00x | 1.00x | 201.9 | 284.0 | 93.552% | 100.00% |
| fp32_eager_nchw | 8 | 37.445 | 37.090 | 43.311 | 213.6 | 1.00x | 1.00x | 270.2 | 408.0 | 93.552% | 100.00% |
| fp32_eager_nchw | 16 | 71.089 | 71.071 | 77.720 | 225.1 | 1.00x | 1.00x | 389.4 | 480.0 | 93.552% | 100.00% |
| fp32_eager_nchw | 32 | 158.505 | 157.179 | 168.734 | 201.9 | 1.00x | 1.00x | 586.8 | 790.0 | 93.552% | 100.00% |
| fp16_eager_nchw | 1 | 2.749 | 2.638 | 3.853 | 363.7 | 3.78x | 3.78x | 314.6 | 466.0 | 93.516% | 99.96% |
| fp16_eager_nchw | 8 | 11.284 | 10.887 | 15.118 | 709.0 | 3.32x | 3.32x | 361.7 | 526.0 | 93.516% | 99.96% |
| fp16_eager_nchw | 16 | 23.445 | 22.578 | 29.311 | 682.4 | 3.03x | 3.03x | 441.1 | 620.0 | 93.516% | 99.96% |
| fp16_eager_nchw | 32 | 52.717 | 52.371 | 59.491 | 607.0 | 3.01x | 3.01x | 570.6 | 804.0 | 93.516% | 99.96% |
| fp16_eager_channels_last | 1 | 2.208 | 2.135 | 3.012 | 453.0 | 4.70x | 4.70x | 443.8 | 640.0 | 93.516% | 99.96% |
| fp16_eager_channels_last | 8 | 10.075 | 9.699 | 13.510 | 794.0 | 3.72x | 3.72x | 487.6 | 698.0 | 93.516% | 99.96% |
| fp16_eager_channels_last | 16 | 20.424 | 19.782 | 25.357 | 783.4 | 3.48x | 3.48x | 564.0 | 778.0 | 93.516% | 99.96% |
| fp16_eager_channels_last | 32 | 43.541 | 42.638 | 50.455 | 734.9 | 3.64x | 3.64x | 687.8 | 888.0 | 93.516% | 99.96% |
| fp16_compiled_nchw | 1 | 1.862 | 1.780 | 2.736 | 537.0 | 5.58x | 5.58x | 570.6 | 764.0 | 93.516% | 99.96% |
| fp16_compiled_nchw | 8 | 8.054 | 7.630 | 11.134 | 993.3 | 4.65x | 4.65x | 606.6 | 808.0 | 93.516% | 99.96% |
| fp16_compiled_nchw | 16 | 15.615 | 15.088 | 20.205 | 1024.6 | 4.55x | 4.55x | 666.4 | 876.0 | 93.516% | 99.96% |
| fp16_compiled_nchw | 32 | 31.101 | 30.782 | 36.647 | 1028.9 | 5.10x | 5.10x | 764.7 | 1012.0 | 93.516% | 99.96% |
| fp16_compiled_channels_last | 1 | 1.843 | 1.769 | 2.724 | 542.5 | 5.63x | 5.63x | 699.8 | 932.0 | 93.516% | 99.96% |
| fp16_compiled_channels_last | 8 | 7.824 | 7.259 | 11.690 | 1022.5 | 4.79x | 4.79x | 735.9 | 976.0 | 93.516% | 99.96% |
| fp16_compiled_channels_last | 16 | 15.571 | 15.035 | 20.295 | 1027.5 | 4.57x | 4.57x | 795.6 | 1044.0 | 93.516% | 99.96% |
| fp16_compiled_channels_last | 32 | 31.075 | 30.725 | 36.621 | 1029.8 | 5.10x | 5.10x | 893.9 | 1180.0 | 93.516% | 99.96% |

## Reproduction

Run `python -m src.benchmarking.final_benchmark`.
Raw graph replay measurements are in `results/final_benchmark_raw.csv`; aggregated batch/configuration results are in `results/final_benchmark_summary.csv`.
