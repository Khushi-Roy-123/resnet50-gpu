# ResNet-50 Inference Regression Summary

Overall result: **PASS**

Baseline: eager FP16/NCHW. Optimized: `torch.compile` FP16/channels-last. Both use the same checkpoint and ordered test set.

## Performance

| Variant | Mean latency (ms) | Median (ms) | Throughput (img/s) | Peak allocated (MiB) | Peak reserved (MiB) |
|---|---:|---:|---:|---:|---:|
| original_eager_fp16 | 25.746 | 23.504 | 621.5 | 217.1 | 278.0 |
| compiled_fp16_channels_last | 17.259 | 16.068 | 927.1 | 188.1 | 238.0 |

## Correctness

- Test images: 3000
- Prediction agreement: 100.0000% (minimum 99.90%)
- Accuracy: 92.9333% baseline, 92.9333% optimized (delta +0.0000 percentage points; maximum allowed drop 0.20)
- Absolute logit error: max 0.046875, mean 0.0042806878
- Finite outputs: pass

## Regression Gates

- Prediction agreement: pass
- Accuracy drop: pass
- Finite logits: pass

The JSON report includes per-variant settings, thresholds, metrics, and individual gate results. A failed gate makes the command exit nonzero.
