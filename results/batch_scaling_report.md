# ResNet-50 Batch-Size Scaling Report

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- Checkpoint: `results/best_model.pth`
- Workload: FP16 autocast, channels-last; eager at batches 1/8/16/32, compiled at all requested sizes
- Measurement: 5 runs, 30 warmups, 100 CUDA Graph replays per run
- Inputs: identical validation-image prefixes for each batch size across modes

## Results

| Execution | Batch | P50 (ms) | P95 (ms) | P99 (ms) | Sustained img/s | Peak allocated (MiB) | Peak reserved (MiB) | Prediction agreement | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| eager | 1 | 2.196 | 3.299 | 3.683 | 408.0 | 254.1 | 323.2 | 100.00% | pass |
| compiled | 1 | 1.842 | 2.383 | 2.674 | 504.1 | 414.1 | 483.2 | 100.00% | pass |
| compiled | 2 | 2.960 | 4.307 | 4.490 | 712.4 | 574.6 | 663.2 | 100.00% | pass |
| compiled | 4 | 4.880 | 5.940 | 6.278 | 811.3 | 735.8 | 823.2 | 100.00% | pass |
| eager | 8 | 10.742 | 13.021 | 17.167 | 737.8 | 903.3 | 1030.0 | 100.00% | pass |
| compiled | 8 | 8.442 | 11.122 | 12.943 | 945.7 | 1055.5 | 1148.4 | 100.00% | pass |
| eager | 16 | 21.277 | 27.001 | 35.742 | 743.1 | 1211.4 | 1392.0 | 100.00% | pass |
| compiled | 16 | 15.777 | 23.542 | 26.872 | 1026.2 | 1180.6 | 1329.2 | 100.00% | pass |
| eager | 32 | 39.714 | 43.874 | 54.146 | 807.6 | 1298.1 | 1503.6 | 100.00% | pass |
| compiled | 32 | 27.635 | 32.048 | 45.387 | 1143.6 | 1248.2 | 1473.6 | 100.00% | pass |
| compiled | 64 | 59.957 | 65.320 | 75.910 | 1066.0 | 1374.8 | 1801.2 | 100.00% | pass |

## Recommended points

- Best sustained throughput: **compiled batch 32** at 1143.6 images/s.
- Best single-request latency (P50): **compiled batch 1** at 1.842 ms.
- Best throughput/latency trade-off: **compiled batch 32**, the lowest-P50 configuration within 95% of peak sustained throughput (1143.6 images/s, 27.635 ms P50).
- Largest compiled batch measured successfully: **64**. No requested compiled batch size exceeded available memory.

CUDA Graph capture and warmup are excluded from latency samples; graph replays are used for both per-replay latency and sustained-throughput timing. Eager measurements are included only at batch sizes 1, 8, 16, and 32. Prediction agreement is checked against an eager FP16/channels-last forward on the same fixed batch prefix.

## Reproduction

Run `python -m src.benchmarking.benchmark_batch_scaling`. Raw graph replay and sustained-throughput observations are in `results/batch_scaling_raw.csv`; aggregated rows and status are in `results/batch_scaling_summary.csv`.
