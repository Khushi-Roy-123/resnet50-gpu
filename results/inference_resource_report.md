# ResNet-50 Inference GPU Resource Analysis

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- Compute capability: 12.0; SMs: 20
- PyTorch: 2.13.0+cu130; inference: FP16 autocast, channels-last, eager
- Batch scaling: warmup 30; 3 runs x 50 CUDA-event iterations per batch
- Timing input: fixed prefix of one held-out test batch of 32 images

## Batch Scaling and Memory

| Batch | Mean latency (ms) | P95 (ms) | Images/s | Peak allocated (MiB) | Peak reserved (MiB) | GPU util avg/max | Memory util avg |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.999 | 3.823 | 333.5 | 131.9 | 156.0 | 59.3/77% | 14.7% |
| 8 | 10.879 | 14.991 | 735.4 | 170.8 | 196.0 | 91.2/100% | 22.1% |
| 16 | 22.417 | 33.527 | 713.8 | 214.3 | 246.0 | 100.0/100% | 30.4% |
| 32 | 45.207 | 53.011 | 707.9 | 306.1 | 328.0 | 100.0/100% | 37.1% |

`allocated` is live PyTorch tensor memory; `reserved` includes caching-allocator blocks. nvidia-smi utilization is sampled for the whole device and may include other processes; memory utilization is not a bandwidth value.

## Launch and Kernel Timing

Across 5 profiled batch-16 inferences, the profiler recorded 1150 CUDA launch API calls (230.0 per inference), 5.581 ms total host launch API time (1.116 ms/inference), and 81.641 ms total device kernel time (16.328 ms/inference).
The host-launch/kernel-time ratio is 6.8%; these are overlapping timelines and are not additive wall time.

## Occupancy and DRAM Bandwidth

Not measured: Nsight Compute exposes occupancy and DRAM-throughput sections, but counter collection failed with `ERR_NVGPUCTRPERM` on this device. No occupancy percentage or physical memory bandwidth is inferred from nvidia-smi utilization or allocator statistics.

## Assessment

Throughput rises 2.12x from batch 1 to batch 32; per-image latency changes from 2.999 ms at batch 1 to 1.413 ms at batch 32. This scaling indicates that small batches leave more GPU parallelism unused and have a larger fixed/launch cost per image.
At batch 16, host launch API time is 6.8% of summed kernel time (with overlap), so the steady-state batch-16 workload is not primarily host-launch-bound. Convolutions dominate the earlier profiler trace, and the batch-size scaling is consistent with compute/occupancy limits at larger batches. A definitive compute-bound versus memory-bound classification is not possible without the denied SM and DRAM counters; treat compute-bound as the leading hypothesis, not a measured roofline result.

## Reproduction

Run `python -m experiments.profiling.analyze_inference_resources`. Batch metrics are written to `results/inference_resource_batch_scaling.csv`.
