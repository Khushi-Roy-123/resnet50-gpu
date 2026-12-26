# Fused Triton Online-Softmax InfoNCE Benchmark

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- PyTorch: 2.15.0+cu132
- Workload: Symmetric InfoNCE (CLIP-style), forward + backward, D=128, FP16, temp=0.07
- Memory metric: Peak extra allocated GPU memory during 1 forward+backward step

| Batch N | Method | Median ms | Peak Extra MiB | Speedup vs Eager | Memory Reduction vs Eager |
|---:|---|---:|---:|---:|---:|
| 256 | pytorch_eager | 1.0657 | 32.503 | 1.0x | 1.0x |
| 256 | pytorch_compile | 0.8084 | 32.378 | 1.318x | 1.004x |
| 256 | triton_fused | 0.9869 | 0.129 | 1.08x | 252.144x |
| 512 | pytorch_eager | 0.8731 | 33.755 | 1.0x | 1.0x |
| 512 | pytorch_compile | 0.474 | 33.257 | 1.842x | 1.015x |
| 512 | triton_fused | 0.4855 | 0.257 | 1.798x | 131.426x |
| 1024 | pytorch_eager | 0.7363 | 38.509 | 1.0x | 1.0x |
| 1024 | pytorch_compile | 0.5849 | 36.513 | 1.259x | 1.055x |
| 1024 | triton_fused | 0.5408 | 0.513 | 1.361x | 75.11x |
| 2048 | pytorch_eager | 1.2946 | 63.017 | 1.0x | 1.0x |
| 2048 | pytorch_compile | 0.7856 | 49.026 | 1.648x | 1.285x |
| 2048 | triton_fused | 1.042 | 1.024 | 1.242x | 61.515x |
| 4096 | pytorch_eager | 8.2576 | 254.033 | 1.0x | 1.0x |
| 4096 | pytorch_compile | 2.9498 | 98.051 | 2.799x | 2.591x |
| 4096 | triton_fused | 3.2769 | 2.048 | 2.52x | 124.048x |
| 8192 | pytorch_eager | 32.4967 | 1020.064 | 1.0x | 1.0x |
| 8192 | pytorch_compile | 16.1154 | 380.205 | 2.017x | 2.683x |
| 8192 | triton_fused | 10.8092 | 4.095 | 3.006x | 249.117x |
