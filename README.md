# ResNet-50 GPU Systems, Custom Triton Kernels & Multimodal Alignment

End-to-end GPU performance-engineering project on **NVIDIA RTX 5050 Laptop (Blackwell, `sm_120`, 20 SMs, 8 GB VRAM)**:

| Pillar | Key Metric | Delta vs. Baseline |
|---|---:|---:|
| **ResNet-50 Inference** (FP16 + `torch.compile` + CUDA Graphs) | **1,212.1 img/s** (B8) / **1.503 ms** (B1) | **7.71×** (B1), **4.77×** (B8) |
| **Custom Triton InfoNCE Kernel** (`N=8,192, D=128`, FP16) | **9.93 ms** / **8.06 MiB** | **3.27× faster**, **127.0× less VRAM** vs. eager (**31.8× less** vs. compile) |
| **Contrastive Fine-Tuning** (CE + Triton InfoNCE) | **93.67%** test acc (93.77% val) | **+0.74 pp** (**10.47%** relative error drop) |
| **Multimodal ResNet50-CLIP** (unseen prompts) | **92.53%** zero-shot test acc | **444.2 img/s** index / **225.7 ms** retrieval (7,301 imgs) |

---

## Hardware & Software Stack

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU (`sm_120`, 20 SMs, 8.08 GB) |
| PyTorch / torchvision | `2.15.0+cu132` / `0.29.2+cu132` |
| Triton / CUDA / cuDNN | `3.9.0` / `13.2` / `92600` |
| Python / Lockfile | `3.11` / `uv.lock` |
| Dataset | Intel Image Classification (`224×224`, 6 classes: 11,227 train / 2,807 val / 3,000 test / 7,301 unlabeled `seg_pred`) |

---

## 1. ResNet-50 Inference Optimization

**Protocol:** 5 independent runs × 100 CUDA Graph replays (30 warmups excluded). **10,000 total timed observations**, independently re-verified in [`results/final_benchmark_validation_report.md`](results/final_benchmark_validation_report.md) with **0 inconsistencies**.

$$\text{Throughput} = \frac{B \times 1000}{\mu_{\text{latency, ms}}}, \qquad \text{Speedup}(B) = \frac{\mu_{\text{FP32 eager}}(B)}{\mu_{\text{cfg}}(B)}$$

| Config | B=1 (ms / img/s) | B=8 (ms / img/s) | B=16 (ms / img/s) | B=32 (ms / img/s) | Speedup (B1 / B8 / B16 / B32) |
|---|---:|---:|---:|---:|---:|
| `fp32_eager_nchw` | 11.589 / 86.3 | 31.489 / 254.1 | 60.578 / 264.1 | 136.265 / 234.8 | 1.00× / 1.00× / 1.00× / 1.00× |
| `fp16_eager_nchw` | 2.444 / 409.1 | 11.376 / 703.2 | 24.085 / 664.3 | 54.430 / 587.9 | 4.74× / 2.77× / 2.52× / 2.50× |
| `fp16_eager_channels_last` | 1.982 / 504.6 | 8.612 / 929.0 | 19.064 / 839.3 | 42.319 / 756.2 | 5.85× / 3.66× / 3.18× / 3.22× |
| `fp16_compiled_nchw` | 1.586 / 630.6 | 6.639 / 1,204.9 | **14.425 / 1,109.2** | **30.518 / 1,048.6** | 7.31× / 4.74× / **4.20×** / **4.47×** |
| `fp16_compiled_channels_last` | **1.503 / 665.3** | **6.600 / 1,212.1** | 15.401 / 1,038.9 | 30.611 / 1,045.4 | **7.71×** / **4.77×** / 3.93× / 4.45× |

**Numerical accuracy gate:** FP32 = **93.552%** | FP16 = **93.516%** ($\Delta = -0.036\text{ pp} \le 0.2\text{ pp}$ threshold) | Prediction agreement = **99.96%** ($\ge 99.9\%$ threshold).

![Inference Throughput](results/figures/01_throughput_vs_batch.png)
![Latency and Speedup](results/figures/02_latency_and_speedup.png)
![Batch Scaling Tradeoff](results/figures/03_batch_scaling_tradeoff.png)

---

## 2. Profiling & Amdahl's Law (Why Residual Kernels Were Not Integrated)

- **Compiled GPU bottleneck:** Convolution = **82.6%** of CUDA self time.
- **Saturation:** `nvidia-smi` GPU utilization hits **100.0%** at B=16 and B=32 (host launch API = **3.7%** of kernel time at B=32).

By **Amdahl's Law**, for a non-dominant op taking fraction $p \ll 1$ of total runtime:

$$S_{\text{max}} = \frac{1}{(1 - p) + p/s} \xrightarrow{s \to \infty} \frac{1}{1 - p}$$

- Residual Add+ReLU sits inside the remaining **17.4%** non-conv budget (alongside BN/pooling/copies). Even optimizing an op with $p = 0.05$ to **$0\text{ ms}$** yields at most $S_{\text{max}} = \frac{1}{0.95} = \mathbf{1.053\times}$.
- Custom CUDA `half2` (`__hadd2`/`__hmax2`, 4-byte alignment check + odd-length tail kernel in [`src/cuda/residual_relu.cu`](src/cuda/residual_relu.cu)) beat scalar CUDA by **1.38–1.89×**, but did **not** beat Triton or `torch.compile` in isolation ([`src/benchmarking/benchmark_residual_triton.py`](src/benchmarking/benchmark_residual_triton.py)). → **Correct engineering decision: do not integrate.**

![GPU Utilization and Memory](results/figures/04_gpu_utilization_and_memory.png)
![Top 10 Convolutions](results/figures/05_top_convolutions_breakdown.png)

---

## 3. Custom Fused Triton Online-Softmax InfoNCE Kernel (Win)

Unlike standard ResNet-50 `Add+ReLU`, PyTorch's InfoNCE materializes the full $N \times N$ logits matrix in HBM ($O(N^2)$ memory + multiple memory-bound passes). [`experiments/contrastive/fused_infonce_triton.py`](experiments/contrastive/fused_infonce_triton.py) implements a **FlashAttention-style tiled online-softmax forward + recomputing backward** in Triton:

$$\text{LSE}_i = \log \sum_{j=0}^{N-1} \exp\!\left(\frac{Q_i \cdot K_j}{\tau}\right), \qquad \mathcal{L}_i = \text{LSE}_i - \frac{Q_i \cdot K_i}{\tau}, \qquad \mathcal{L}_{\text{sym}} = \frac{1}{2}\!\left(\mathcal{L}(Q \to K) + \mathcal{L}(K \to Q)\right)$$

$$\frac{\partial \mathcal{L}}{\partial Q_i} = \frac{1}{\tau}\sum_{j=0}^{N-1} g_i\!\left(e^{S_{ij} - \text{LSE}_i} - \delta_{ij}\right) K_j, \qquad \frac{\partial \mathcal{L}}{\partial K_j} = \frac{1}{\tau}\sum_{i=0}^{N-1} g_i\!\left(e^{S_{ij} - \text{LSE}_i} - \delta_{ij}\right) Q_i$$

- **Memory complexity:** $O(N^2) \to O(N)$ (stores only `lse[N]` in FP32; clean measurement includes `q.grad`, `k.grad`, and `dq`/`dk` temporaries with cuBLAS prewarmed and warmup tensors freed).
- **Numerical verification (fwd + bwd vs. FP32 ref):**
  - `N=64, D=128, FP16`: $|\Delta \mathcal{L}| = 9.8\times 10^{-5}$, $\max|\Delta dQ| = 5.1\times 10^{-5}$, $\max|\Delta dK| = 4.5\times 10^{-5}$
  - `N=130, D=128, FP16`: $|\Delta \mathcal{L}| = 3.0\times 10^{-5}$, $\max|\Delta dQ| = 4.1\times 10^{-5}$, $\max|\Delta dK| = 3.2\times 10^{-5}$
  - `N=512, D=128, BF16`: $|\Delta \mathcal{L}| = 6.0\times 10^{-6}$, $\max|\Delta dQ| = 6.2\times 10^{-5}$, $\max|\Delta dK| = 8.8\times 10^{-5}$

| $N$ (`D=128`, FP16) | Eager `1×` (ms / MiB) | `torch.compile` `1×` (ms / MiB) | **Triton Fused (ms / MiB)** | Speedup vs. Eager / Compile `1×` | VRAM Reduction vs. Eager / Compile `1×` |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.407 / 32.25 | 0.257 / 32.25 | 0.351 / **0.25** | 1.16× / 0.73× | **127.3×** / **127.3×** |
| 512 | 0.299 / 32.75 | 0.285 / 32.75 | 0.397 / **0.51** | 0.75× / 0.72× | **64.8×** / **64.8×** |
| 1,024 | 0.335 / 34.50 | 0.278 / 34.50 | 0.457 / **1.01** | 0.73× / 0.61× | **34.2×** / **34.2×** |
| 2,048 | 1.209 / 64.02 | 0.500 / 41.00 | 0.771 / **2.02** | 1.57× / 0.65× | **31.7×** / **20.3×** |
| 4,096 | 7.053 / 256.03 | 1.510 / 66.00 | 2.623 / **4.03** | 2.69× / 0.58× | **63.5×** / **16.4×** |
| **8,192** | 32.482 / **1,024.06** | **9.032** / **256.20** | 9.933 / **8.06** | **3.27×** / 0.91× | **127.0×** / **31.8×** |

*Note: At `N=8,192`, `triton_fused` scales strictly linearly (`0.25 → 0.51 → 1.01 → 2.02 → 4.03 → 8.06 MiB`). Against `torch.compile_1x` (which computes `logits = (q @ k.T).float() / temp` once and reuses `logits.T`), Triton cuts VRAM by **31.8×** while trading latency (0.91× in this run; varies with GPU clocks/Inductor fusion because Triton recomputes tiles in backward).*

![Triton InfoNCE Speed and Memory](results/figures/06_infonce_triton_speed_and_memory.png)

---

## 4. Contrastive Fine-Tuning (ResNet-50)

Joint objective (Stage 1: 2 epochs head warmup, `lr=1e-3`; Stage 2: 6 epochs `layer4` + classifier + `2048→512→128` projector, `lr=1e-4`, `B=32`, $\tau=0.07$, $\lambda=0.5$):

$$\mathcal{L} = \frac{1}{2}\big(\text{CE}(x_1, y) + \text{CE}(x_2, y)\big) + \lambda\,\mathcal{L}_{\text{contrastive}}(z_1, z_2)$$

| Objective | Best Val Acc | Test Acc | Test Error ($1 - \text{Acc}$) | Relative Error Drop | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| CE-only baseline | 93.52% | 92.93% | 7.07% | — | — |
| Hybrid CE + SupCon | 93.62% | 93.40% | 6.60% | **6.65%** | 555.9 MiB |
| **Hybrid CE + Fused Triton InfoNCE** | **93.77%** | **93.67%** | **6.33%** | **10.47%** | 555.9 MiB |

$$\text{Relative error reduction} = \frac{7.07\% - 6.33\%}{7.07\%} = \mathbf{10.47\%}$$

![Contrastive Training Results](results/figures/07_contrastive_training_results.png)

---

## 5. Multimodal ResNet50-CLIP & Retrieval (`seg_pred/`)

Self-contained architecture ([`experiments/multimodal/model.py`](experiments/multimodal/model.py), zero external NLP downloads):
- **Image encoder:** Frozen contrastive ResNet-50 (`best_triton_infonce_model.pth`) + `2048→256→128` MLP → $\hat{v} \in \mathbb{R}^{128},\ \|\hat{v}\|_2 = 1$.
- **Text encoder:** 2-layer Transformer (`d=192`, 4 heads, vocab `183`) + masked mean pool + MLP → $\hat{t} \in \mathbb{R}^{128},\ \|\hat{t}\|_2 = 1$.
- **Training:** `B=128`, 6 epochs, $\tau=0.07$: $\mathcal{L} = \mathcal{L}_{\text{proto}} + 0.25\,\mathcal{L}_{\text{Triton-InfoNCE}}(\hat{v}, \hat{t})$.

| Metric | Value |
|---|---:|
| Val Zero-Shot Acc (strictly unseen prompts) | **92.84%** |
| Test Zero-Shot Acc (seen prompts) | **93.13%** |
| Test Zero-Shot Acc (strictly unseen prompts) | **92.53%** |
| Peak Training VRAM (`B=128`) | **1,091.5 MiB** |
| Unlabeled corpus indexed (`seg_pred/`) | **7,301 imgs** in **16.44s** (**444.2 img/s**) |
| Batched text→image retrieval (6 queries × 7,301 imgs) | **225.69 ms** |
| Predicted class counts (`seg_pred/`) | `buildings: 1,007 · forest: 1,180 · glacier: 1,351 · mountain: 1,190 · sea: 1,213 · street: 1,360` |

![Multimodal CLIP Results](results/figures/08_clip_multimodal_results.png)

---

## Commands

```bash
# Canonical ResNet-50 inference benchmark + independent validation
.venv/bin/python -m src.benchmarking.final_benchmark
.venv/bin/python -m src.benchmarking.validate_final_results

# Custom fused Triton InfoNCE correctness + latency/VRAM benchmark
.venv/bin/python -m experiments.contrastive.benchmark_infonce

# Contrastive ResNet-50 fine-tuning (Triton InfoNCE vs. SupCon)
.venv/bin/python -m experiments.contrastive.train_supcon --loss triton_infonce --batch-size 32 --epochs-head 2 --epochs-fine 6
.venv/bin/python -m experiments.contrastive.train_supcon --loss supcon --batch-size 32 --epochs-head 2 --epochs-fine 6

# Multimodal ResNet50-CLIP alignment + text-to-image retrieval (7,301 imgs)
.venv/bin/python -m experiments.multimodal.train_clip --batch-size 128 --epochs 6
.venv/bin/python -m experiments.multimodal.retrieve

# Regenerate all 8 PNG charts
.venv/bin/python scripts/generate_figures.py
```

Dataset layout, SHA-256 checkpoint verification, and training reproduction: [`DATASET_CHECKPOINT.md`](DATASET_CHECKPOINT.md).
