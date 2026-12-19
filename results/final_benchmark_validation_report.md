# Final Benchmark Independent Validation

## Scope and Method

This validator reads only `results/final_benchmark_raw.csv` and `results/final_benchmark_summary.csv`. It does not load the model, rerun training, or modify benchmark/model/checkpoint files.

- Raw replay count: 500 expected per configuration/batch.
- Mean latency: arithmetic mean of replay latencies.
- P50/P95: percentile of replay latencies; P95 uses NumPy linear percentile.
- Throughput: `batch_size * 1000 / mean_latency_ms`.
- Run variability: standard deviation of the five independent run means.
- Performance-variability test: candidate and baseline run means are considered unresolved when their absolute difference is at most the sum of their run-level standard deviations.
- Accuracy gate: validation accuracy drop from FP32 baseline <= 0.2 percentage points.
- Prediction gate: >= 99.9% agreement with the FP32 eager NCHW baseline.

## Independent Recalculation

- Recalculated replay observations: 10000
- Expected configuration/batch groups: 20
- Memory peak: each run peak is read from raw rows; summary peak is the mean of the independent-run peaks.

| Configuration | Batch | Samples | Mean ms | Median ms | P95 ms | Throughput img/s | Run-mean latency std ms | Run-throughput std img/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32_eager_nchw | 1 | 500 | 11.589 | 10.984 | 15.415 | 86.3 | 0.207 | 1.5 |
| fp32_eager_nchw | 8 | 500 | 31.489 | 31.404 | 36.517 | 254.1 | 0.265 | 2.1 |
| fp32_eager_nchw | 16 | 500 | 60.578 | 59.942 | 69.370 | 264.1 | 1.680 | 7.1 |
| fp32_eager_nchw | 32 | 500 | 136.265 | 135.779 | 143.255 | 234.8 | 0.278 | 0.5 |
| fp16_eager_nchw | 1 | 500 | 2.444 | 2.258 | 3.053 | 409.1 | 0.262 | 42.5 |
| fp16_eager_nchw | 8 | 500 | 11.376 | 10.846 | 15.068 | 703.2 | 0.127 | 7.9 |
| fp16_eager_nchw | 16 | 500 | 24.085 | 23.081 | 30.685 | 664.3 | 0.779 | 20.9 |
| fp16_eager_nchw | 32 | 500 | 54.430 | 54.509 | 59.125 | 587.9 | 0.409 | 4.4 |
| fp16_eager_channels_last | 1 | 500 | 1.982 | 1.799 | 2.473 | 504.6 | 0.270 | 66.4 |
| fp16_eager_channels_last | 8 | 500 | 8.612 | 8.179 | 11.220 | 929.0 | 0.238 | 25.3 |
| fp16_eager_channels_last | 16 | 500 | 19.064 | 18.696 | 22.760 | 839.3 | 0.315 | 13.7 |
| fp16_eager_channels_last | 32 | 500 | 42.319 | 40.803 | 50.725 | 756.2 | 0.257 | 4.6 |
| fp16_compiled_nchw | 1 | 500 | 1.586 | 1.471 | 1.908 | 630.6 | 0.184 | 69.8 |
| fp16_compiled_nchw | 8 | 500 | 6.639 | 6.507 | 7.648 | 1204.9 | 0.175 | 31.4 |
| fp16_compiled_nchw | 16 | 500 | 14.425 | 14.269 | 15.902 | 1109.2 | 0.161 | 12.3 |
| fp16_compiled_nchw | 32 | 500 | 30.518 | 29.920 | 35.603 | 1048.6 | 0.438 | 14.8 |
| fp16_compiled_channels_last | 1 | 500 | 1.503 | 1.416 | 2.052 | 665.3 | 0.216 | 81.4 |
| fp16_compiled_channels_last | 8 | 500 | 6.600 | 6.199 | 8.760 | 1212.1 | 0.264 | 46.9 |
| fp16_compiled_channels_last | 16 | 500 | 15.401 | 15.041 | 18.951 | 1038.9 | 0.313 | 21.1 |
| fp16_compiled_channels_last | 32 | 500 | 30.611 | 30.040 | 34.960 | 1045.4 | 0.692 | 22.9 |

## Speedups and Variability

| Configuration | Batch | Latency speedup | Throughput speedup | Latency variability | Throughput variability |
|---|---:|---:|---:|---|---|
| fp32_eager_nchw | 1 | 1.00x | 1.00x | baseline | baseline |
| fp32_eager_nchw | 8 | 1.00x | 1.00x | baseline | baseline |
| fp32_eager_nchw | 16 | 1.00x | 1.00x | baseline | baseline |
| fp32_eager_nchw | 32 | 1.00x | 1.00x | baseline | baseline |
| fp16_eager_nchw | 1 | 4.74x | 4.74x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_nchw | 8 | 2.77x | 2.77x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_nchw | 16 | 2.52x | 2.52x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_nchw | 32 | 2.50x | 2.50x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_channels_last | 1 | 5.85x | 5.85x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_channels_last | 8 | 3.66x | 3.66x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_channels_last | 16 | 3.18x | 3.18x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_channels_last | 32 | 3.22x | 3.22x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_nchw | 1 | 7.31x | 7.31x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_nchw | 8 | 4.74x | 4.74x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_nchw | 16 | 4.20x | 4.20x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_nchw | 32 | 4.47x | 4.47x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_channels_last | 1 | 7.71x | 7.71x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_channels_last | 8 | 4.77x | 4.77x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_channels_last | 16 | 3.93x | 3.93x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_channels_last | 32 | 4.45x | 4.45x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |

## Accuracy and Prediction Gates

| Configuration | Batch | Validation accuracy | Accuracy drop | FP32 prediction agreement | Accuracy gate | Prediction gate |
|---|---:|---:|---:|---:|---|---|
| fp32_eager_nchw | 1 | 93.552% | 0.000 pp | 100.00% | PASS | PASS |
| fp32_eager_nchw | 8 | 93.552% | 0.000 pp | 100.00% | PASS | PASS |
| fp32_eager_nchw | 16 | 93.552% | 0.000 pp | 100.00% | PASS | PASS |
| fp32_eager_nchw | 32 | 93.552% | 0.000 pp | 100.00% | PASS | PASS |
| fp16_eager_nchw | 1 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_eager_nchw | 8 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_eager_nchw | 16 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_eager_nchw | 32 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_eager_channels_last | 1 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_eager_channels_last | 8 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_eager_channels_last | 16 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_eager_channels_last | 32 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_compiled_nchw | 1 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_compiled_nchw | 8 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_compiled_nchw | 16 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_compiled_nchw | 32 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_compiled_channels_last | 1 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_compiled_channels_last | 8 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_compiled_channels_last | 16 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |
| fp16_compiled_channels_last | 32 | 93.516% | 0.036 pp | 99.96% | PASS | PASS |

## Variability Flags

- Differences unresolved against FP32 baseline: 0.
- No latency differences were unresolved by run variability.

## Inconsistency Findings

- No discrepancies found in sample counts or recalculated summary fields.
