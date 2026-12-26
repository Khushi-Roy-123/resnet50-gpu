# Fused Triton Online-Softmax InfoNCE Benchmark (Clean Audit)

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- PyTorch: 2.15.0+cu132
- Workload: Symmetric InfoNCE (CLIP-style), forward + backward, D=128, FP16, temp=0.07
- Memory metric: Peak extra allocated GPU memory during loss forward + backward + grads (cuBLAS prewarmed, warmup tensors freed)
- Note: `pytorch_eager` and `pytorch_compile_1x` compute `logits = (q @ k.T).float() / temp` once and reuse `logits.T`; `pytorch_compile_2x` computes both directions separately.

| Batch N | Method | Median ms | Peak Extra MiB | Speedup vs Eager | Memory Reduction vs Eager |
|---:|---|---:|---:|---:|---:|
| 256 | pytorch_eager | 0.3083 | 32.251 | 1.0x | 1.0x |
| 256 | pytorch_compile_2x | 0.3343 | 32.376 | 0.922x | 0.996x |
| 256 | pytorch_compile_1x | 0.2361 | 32.251 | 1.306x | 1.0x |
| 256 | triton_fused | 0.3604 | 0.253 | 0.855x | 127.264x |
| 512 | pytorch_eager | 0.2695 | 32.751 | 1.0x | 1.0x |
| 512 | pytorch_compile_2x | 0.4031 | 33.258 | 0.669x | 0.985x |
| 512 | pytorch_compile_1x | 0.3548 | 32.751 | 0.76x | 1.0x |
| 512 | triton_fused | 0.3496 | 0.505 | 0.771x | 64.806x |
| 1024 | pytorch_eager | 0.2849 | 34.501 | 1.0x | 1.0x |
| 1024 | pytorch_compile_2x | 0.3476 | 36.514 | 0.82x | 0.945x |
| 1024 | pytorch_compile_1x | 0.2836 | 34.501 | 1.004x | 1.0x |
| 1024 | triton_fused | 0.436 | 1.009 | 0.653x | 34.184x |
| 2048 | pytorch_eager | 1.2084 | 64.018 | 1.0x | 1.0x |
| 2048 | pytorch_compile_2x | 0.5516 | 49.027 | 2.191x | 1.306x |
| 2048 | pytorch_compile_1x | 0.5239 | 41.001 | 2.307x | 1.561x |
| 2048 | triton_fused | 0.7279 | 2.017 | 1.66x | 31.738x |
| 4096 | pytorch_eager | 7.2257 | 256.033 | 1.0x | 1.0x |
| 4096 | pytorch_compile_2x | 2.1269 | 98.052 | 3.397x | 2.611x |
| 4096 | pytorch_compile_1x | 1.5865 | 66.001 | 4.554x | 3.879x |
| 4096 | triton_fused | 2.5659 | 4.033 | 2.816x | 63.489x |
| 8192 | pytorch_eager | 33.13 | 1024.064 | 1.0x | 1.0x |
| 8192 | pytorch_compile_2x | 13.4534 | 384.205 | 2.463x | 2.665x |
| 8192 | pytorch_compile_1x | 9.294 | 256.197 | 3.565x | 3.997x |
| 8192 | triton_fused | 9.4047 | 8.064 | 3.523x | 126.993x |
