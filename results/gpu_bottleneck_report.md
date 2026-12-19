# Compiled ResNet-50 GPU Bottleneck Analysis

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU; compute capability 12.0; 20 SMs
- PyTorch 2.13.0+cu130; checkpoint `results/best_model.pth`
- Compiled inference, FP16 autocast, channels-last; batch sizes 1, 8, 16, 32
- Warmup: 30; latency samples: 300 CUDA-event forwards per batch; profiler window: 5 forwards per batch

## Scaling, utilization, and memory

| Batch | Mean latency (ms) | P95 (ms) | Images/s | GPU util avg/max (samples) | Memory util avg | Peak allocated (MiB) | Peak reserved (MiB) | Kernel ms/inference | Launch ms/inference |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.710 | 4.026 | 369.0 | 42.0/56% (8) | 11.5% | 149.6 | 194.0 | 1.484 | 1.141 |
| 8 | 8.253 | 12.308 | 969.3 | 88.3/100% (25) | 19.0% | 172.4 | 194.0 | 4.870 | 0.819 |
| 16 | 17.094 | 23.332 | 936.0 | 100.0/100% (52) | 29.5% | 199.1 | 246.0 | 11.849 | 1.052 |
| 32 | 31.939 | 39.331 | 1001.9 | 100.0/100% (96) | 32.5% | 256.2 | 346.0 | 28.474 | 1.062 |

GPU utilization and memory utilization are sampled by nvidia-smi over the whole device; other processes can affect these values. Memory utilization is an activity percentage, not a byte/s measurement. PyTorch allocated and reserved memory are allocator peaks during the latency phase.

## CPU, kernels, and bandwidth

CUDA kernel time/count and CPU launch API time/count come from PyTorch Profiler. CPU launch and GPU execution overlap; do not add them as wall time. Convolution FLOPs are profiler estimates, not hardware-counter measurements.
Nsight query status: permission_denied (Nsight Compute returned ERR_NVGPUCTRPERM).
SM occupancy, active warps, and physical DRAM throughput/bandwidth are reported as unavailable unless hardware-counter permissions are granted. No bandwidth estimate is substituted for a measurement.

## Top kernels

### Batch 1
- 1.544 ms total, 45 calls: `sm80_xmma_fprop_implicit_gemm_f16f16_f16f32_f32_nhwckrsc_nhwc_tilesize64x32x64_stage5_warpsize2x2x1_g1_tensor16x8x16_t1r3s3_execute_kernel__5x_cudnn`
- 1.430 ms total, 85 calls: `sm80_xmma_fprop_implicit_gemm_indexed_f16f16_f16f32_f32_nhwckrsc_nhwc_tilesize64x32x64_stage5_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn`
- 0.655 ms total, 60 calls: `void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_64x1_tn_align8>(cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_64x1_tn_align8::Params)`
- 0.430 ms total, 15 calls: `triton_poi_fused__to_copy_26`
- 0.322 ms total, 25 calls: `triton_poi_fused__to_copy_28`
### Batch 8
- 3.897 ms total, 55 calls: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_f16_s16816fprop_optimized_f16_64x64_64x5_nhwc_align8>(cutlass_tensorop_f16_s16816fprop_optimized_f16_64x64_64x5_nhwc_align8::Params)`
- 2.012 ms total, 30 calls: `void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_32x1_tn_align8>(cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_32x1_tn_align8::Params)`
- 1.942 ms total, 35 calls: `void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_64x1_tn_align8>(cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_64x1_tn_align8::Params)`
- 1.746 ms total, 15 calls: `sm80_xmma_fprop_implicit_gemm_f16f16_f16f32_f32_nhwckrsc_nhwc_tilesize64x64x64_stage4_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn`
- 1.344 ms total, 25 calls: `void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x64_32x6_tn_align8>(cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x64_32x6_tn_align8::Params)`
### Batch 16
- 9.389 ms total, 55 calls: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_f16_s16816fprop_optimized_f16_64x128_64x3_nhwc_align8>(cutlass_tensorop_f16_s16816fprop_optimized_f16_64x128_64x3_nhwc_align8::Params)`
- 5.580 ms total, 30 calls: `void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_32x1_tn_align8>(cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_32x1_tn_align8::Params)`
- 5.356 ms total, 50 calls: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_f16_s16816fprop_optimized_f16_128x128_32x3_nhwc_align8>(cutlass_tensorop_f16_s16816fprop_optimized_f16_128x128_32x3_nhwc_align8::Params)`
- 3.815 ms total, 25 calls: `void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x64_32x6_tn_align8>(cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x64_32x6_tn_align8::Params)`
- 3.530 ms total, 15 calls: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_f16_s16816fprop_optimized_f16_64x64_64x5_nhwc_align8>(cutlass_tensorop_f16_s16816fprop_optimized_f16_64x64_64x5_nhwc_align8::Params)`
### Batch 32
- 30.266 ms total, 90 calls: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_f16_s16816fprop_optimized_f16_128x128_32x3_nhwc_align8>(cutlass_tensorop_f16_s16816fprop_optimized_f16_128x128_32x3_nhwc_align8::Params)`
- 22.089 ms total, 40 calls: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_f16_s16816fprop_optimized_f16_128x64_32x6_nhwc_align8>(cutlass_tensorop_f16_s16816fprop_optimized_f16_128x64_32x6_nhwc_align8::Params)`
- 16.548 ms total, 25 calls: `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_f16_s16816fprop_optimized_f16_64x64_64x5_nhwc_align8>(cutlass_tensorop_f16_s16816fprop_optimized_f16_64x64_64x5_nhwc_align8::Params)`
- 11.914 ms total, 45 calls: `void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x64_32x6_tn_align8>(cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x64_32x6_tn_align8::Params)`
- 6.388 ms total, 5 calls: `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_f16f16_f16f32_f32_nhwckrsc_nhwc_tilesize128x32x16_stage1_warpsize4x1x1_g1_tensor16x8x16_aligna2_alignc4_execute_kernel__5x_cudnn`

## Classification

**primarily compute/SM-saturation-limited (provisional)**

At batch 32, sampled GPU utilization was 100.0%; throughput increased only 1.07x from batch 16 to 32; host launch API time was 3.7% of summed kernel time. Nsight hardware counters are unavailable, so physical SM activity, occupancy, and DRAM bandwidth cannot be used to distinguish compute- from memory-bound execution conclusively.

This is evidence-based but provisional without SM/DRAM counters. Use the kernel CSV for per-kernel times by batch size and the batch CSV for all measured and estimated fields.

## Reproduction

Run `python -m experiments.profiling.analyze_gpu_bottlenecks`.
