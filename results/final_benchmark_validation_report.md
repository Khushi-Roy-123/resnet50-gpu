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
| fp32_eager_nchw | 1 | 500 | 10.384 | 9.978 | 13.699 | 96.3 | 0.113 | 1.0 |
| fp32_eager_nchw | 8 | 500 | 37.445 | 37.090 | 43.311 | 213.6 | 1.375 | 7.8 |
| fp32_eager_nchw | 16 | 500 | 71.089 | 71.071 | 77.720 | 225.1 | 0.942 | 3.0 |
| fp32_eager_nchw | 32 | 500 | 158.505 | 157.179 | 168.734 | 201.9 | 5.051 | 6.4 |
| fp16_eager_nchw | 1 | 500 | 2.749 | 2.638 | 3.853 | 363.7 | 0.436 | 49.4 |
| fp16_eager_nchw | 8 | 500 | 11.284 | 10.887 | 15.118 | 709.0 | 0.108 | 6.7 |
| fp16_eager_nchw | 16 | 500 | 23.445 | 22.578 | 29.311 | 682.4 | 0.741 | 21.0 |
| fp16_eager_nchw | 32 | 500 | 52.717 | 52.371 | 59.491 | 607.0 | 0.717 | 8.2 |
| fp16_eager_channels_last | 1 | 500 | 2.208 | 2.135 | 3.012 | 453.0 | 0.343 | 62.2 |
| fp16_eager_channels_last | 8 | 500 | 10.075 | 9.699 | 13.510 | 794.0 | 0.083 | 6.5 |
| fp16_eager_channels_last | 16 | 500 | 20.424 | 19.782 | 25.357 | 783.4 | 0.571 | 21.5 |
| fp16_eager_channels_last | 32 | 500 | 43.541 | 42.638 | 50.455 | 734.9 | 0.212 | 3.6 |
| fp16_compiled_nchw | 1 | 500 | 1.862 | 1.780 | 2.736 | 537.0 | 0.335 | 87.8 |
| fp16_compiled_nchw | 8 | 500 | 8.054 | 7.630 | 11.134 | 993.3 | 0.297 | 36.2 |
| fp16_compiled_nchw | 16 | 500 | 15.615 | 15.088 | 20.205 | 1024.6 | 0.537 | 34.5 |
| fp16_compiled_nchw | 32 | 500 | 31.101 | 30.782 | 36.647 | 1028.9 | 0.260 | 8.6 |
| fp16_compiled_channels_last | 1 | 500 | 1.843 | 1.769 | 2.724 | 542.5 | 0.351 | 91.8 |
| fp16_compiled_channels_last | 8 | 500 | 7.824 | 7.259 | 11.690 | 1022.5 | 0.612 | 85.1 |
| fp16_compiled_channels_last | 16 | 500 | 15.571 | 15.035 | 20.295 | 1027.5 | 0.638 | 40.3 |
| fp16_compiled_channels_last | 32 | 500 | 31.075 | 30.725 | 36.621 | 1029.8 | 0.391 | 12.8 |

## Speedups and Variability

| Configuration | Batch | Latency speedup | Throughput speedup | Latency variability | Throughput variability |
|---|---:|---:|---:|---|---|
| fp32_eager_nchw | 1 | 1.00x | 1.00x | baseline | baseline |
| fp32_eager_nchw | 8 | 1.00x | 1.00x | baseline | baseline |
| fp32_eager_nchw | 16 | 1.00x | 1.00x | baseline | baseline |
| fp32_eager_nchw | 32 | 1.00x | 1.00x | baseline | baseline |
| fp16_eager_nchw | 1 | 3.78x | 3.78x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_nchw | 8 | 3.32x | 3.32x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_nchw | 16 | 3.03x | 3.03x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_nchw | 32 | 3.01x | 3.01x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_channels_last | 1 | 4.70x | 4.70x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_channels_last | 8 | 3.72x | 3.72x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_channels_last | 16 | 3.48x | 3.48x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_eager_channels_last | 32 | 3.64x | 3.64x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_nchw | 1 | 5.58x | 5.58x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_nchw | 8 | 4.65x | 4.65x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_nchw | 16 | 4.55x | 4.55x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_nchw | 32 | 5.10x | 5.10x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_channels_last | 1 | 5.63x | 5.63x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_channels_last | 8 | 4.79x | 4.79x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_channels_last | 16 | 4.57x | 4.57x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |
| fp16_compiled_channels_last | 32 | 5.10x | 5.10x | resolved at 1-sigma run variability | resolved at 1-sigma run variability |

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
