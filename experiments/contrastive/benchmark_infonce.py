from __future__ import annotations

import csv
import gc
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from experiments.contrastive.fused_infonce_triton import (
    fused_symmetric_infonce_loss,
    pytorch_symmetric_infonce_loss,
)

DEVICE = "cuda"
RESULTS_DIR = Path("results")


def pytorch_1x_symmetric_infonce(q: torch.Tensor, k: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    logits = (q @ k.T).float() / temperature
    labels = torch.arange(q.shape[0], device=q.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def check_correctness():
    print("\n=== Correctness Check (Forward + Backward Gradients) ===")
    torch.manual_seed(42)

    cases = [
        (64, 128, torch.float16),
        (130, 128, torch.float16),
        (256, 256, torch.float16),
        (512, 128, torch.bfloat16),
        (128, 128, torch.float32),
    ]

    for N, D, dtype in cases:
        q_base = F.normalize(torch.randn(N, D, device=DEVICE, dtype=torch.float32), dim=-1)
        k_base = F.normalize(torch.randn(N, D, device=DEVICE, dtype=torch.float32), dim=-1)

        q_ref = q_base.clone().requires_grad_(True)
        k_ref = k_base.clone().requires_grad_(True)
        loss_ref = pytorch_1x_symmetric_infonce(q_ref, k_ref, temperature=0.07)
        loss_ref.backward()

        q_tri = q_base.to(dtype).detach().requires_grad_(True)
        k_tri = k_base.to(dtype).detach().requires_grad_(True)
        loss_tri = fused_symmetric_infonce_loss(q_tri, k_tri, temperature=0.07)
        loss_tri.backward()

        loss_err = (loss_tri.float() - loss_ref.float()).abs().item()
        dq_err = (q_tri.grad.float() - q_ref.grad.float()).abs().max().item()
        dk_err = (k_tri.grad.float() - k_ref.grad.float()).abs().max().item()

        tol_loss = 2e-2 if dtype in (torch.float16, torch.bfloat16) else 2e-3
        tol_grad = 2e-2 if dtype in (torch.float16, torch.bfloat16) else 2e-3

        status = "PASS" if (loss_err < tol_loss and dq_err < tol_grad and dk_err < tol_grad) else "FAIL"
        print(
            f"  [{status}] N={N:4d} D={D:3d} {str(dtype):14s} | "
            f"loss_err={loss_err:.6f} dq_err={dq_err:.6f} dk_err={dk_err:.6f}"
        )
        if status == "FAIL":
            raise RuntimeError(f"Correctness failed for N={N}, D={D}, dtype={dtype}")

    print("All correctness checks passed!\n")


def measure_fwd_bwd(fn, q_src: torch.Tensor, k_src: torch.Tensor, warmup: int = 10, reps: int = 30):
    _ = q_src @ k_src.T
    torch.cuda.synchronize()

    for _ in range(warmup):
        qw = q_src.detach().clone().requires_grad_(True)
        kw = k_src.detach().clone().requires_grad_(True)
        loss_w = fn(qw, kw)
        loss_w.backward()
        del qw, kw, loss_w
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    q = q_src.detach().clone().requires_grad_(True)
    k = k_src.detach().clone().requires_grad_(True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()

    loss = fn(q, k)
    loss.backward()
    torch.cuda.synchronize()
    peak_extra_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)
    del q, k, loss
    gc.collect()

    times = []
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)

    for _ in range(reps):
        q = q_src.detach().requires_grad_(True)
        k = k_src.detach().requires_grad_(True)
        q.grad = None
        k.grad = None
        torch.cuda.synchronize()
        start_evt.record()
        loss = fn(q, k)
        loss.backward()
        end_evt.record()
        torch.cuda.synchronize()
        times.append(start_evt.elapsed_time(end_evt))

    return statistics.median(times), peak_extra_mib


def main():
    check_correctness()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    D = 128
    dtype = torch.float16
    batch_sizes = [256, 512, 1024, 2048, 4096, 8192]

    compiled_1x = torch.compile(lambda q, k: pytorch_1x_symmetric_infonce(q, k, temperature=0.07))
    compiled_2x = torch.compile(lambda q, k: pytorch_symmetric_infonce_loss(q, k, temperature=0.07))

    methods = [
        ("pytorch_eager", lambda q, k: pytorch_1x_symmetric_infonce(q, k, temperature=0.07)),
        ("pytorch_compile_2x", compiled_2x),
        ("pytorch_compile_1x", compiled_1x),
        ("triton_fused", lambda q, k: fused_symmetric_infonce_loss(q, k, temperature=0.07)),
    ]

    rows = []
    print("=== Symmetric InfoNCE Forward+Backward Benchmark (D=128, FP16, Clean Memory) ===")
    print(f"{'Batch N':>8s} | {'Method':>20s} | {'Median ms':>10s} | {'Peak Extra MiB':>14s} | {'vs Eager':>16s}")
    print("-" * 80)

    for N in batch_sizes:
        torch.manual_seed(42)
        q_src = F.normalize(torch.randn(N, D, device=DEVICE, dtype=dtype), dim=-1)
        k_src = F.normalize(torch.randn(N, D, device=DEVICE, dtype=dtype), dim=-1)

        eager_ms = None
        eager_mem = None
        for name, fn in methods:
            try:
                reps = 30 if N <= 2048 else 15
                ms, mem_mib = measure_fwd_bwd(fn, q_src, k_src, warmup=10, reps=reps)
                if name == "pytorch_eager":
                    eager_ms = ms
                    eager_mem = mem_mib
                speedup = (eager_ms / ms) if eager_ms is not None else 1.0
                mem_ratio = (eager_mem / mem_mib) if (eager_mem is not None and mem_mib > 0) else 1.0
                print(
                    f"{N:8d} | {name:>20s} | {ms:10.3f} | {mem_mib:14.2f} | {speedup:6.2f}x / {mem_ratio:5.1f}x"
                )
                rows.append({
                    "N": N,
                    "D": D,
                    "dtype": "fp16",
                    "method": name,
                    "median_ms": round(ms, 4),
                    "peak_extra_mib": round(mem_mib, 3),
                    "speedup_vs_eager": round(speedup, 3),
                    "mem_reduction_vs_eager": round(mem_ratio, 3),
                })
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"{N:8d} | {name:>20s} |        OOM |            OOM |             N/A")
                rows.append({
                    "N": N,
                    "D": D,
                    "dtype": "fp16",
                    "method": name,
                    "median_ms": "OOM",
                    "peak_extra_mib": "OOM",
                    "speedup_vs_eager": "N/A",
                    "mem_reduction_vs_eager": "N/A",
                })
        print("-" * 80)

    csv_path = RESULTS_DIR / "contrastive_infonce_benchmark.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "N", "D", "dtype", "method", "median_ms",
                "peak_extra_mib", "speedup_vs_eager", "mem_reduction_vs_eager",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    md_path = RESULTS_DIR / "contrastive_infonce_report.md"
    lines = [
        "# Fused Triton Online-Softmax InfoNCE Benchmark (Clean Audit)",
        "",
        f"- GPU: {torch.cuda.get_device_name(0)}",
        f"- PyTorch: {torch.__version__}",
        "- Workload: Symmetric InfoNCE (CLIP-style), forward + backward, D=128, FP16, temp=0.07",
        "- Memory metric: Peak extra allocated GPU memory during loss forward + backward + grads (cuBLAS prewarmed, warmup tensors freed)",
        "- Note: `pytorch_eager` and `pytorch_compile_1x` compute `logits = (q @ k.T).float() / temp` once and reuse `logits.T`; `pytorch_compile_2x` computes both directions separately.",
        "",
        "| Batch N | Method | Median ms | Peak Extra MiB | Speedup vs Eager | Memory Reduction vs Eager |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['N']} | {r['method']} | {r['median_ms']} | {r['peak_extra_mib']} "
            f"| {r['speedup_vs_eager']}x | {r['mem_reduction_vs_eager']}x |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines))
    print(f"\nSaved benchmark CSV to {csv_path}")
    print(f"Saved benchmark report to {md_path}")


if __name__ == "__main__":
    main()

# Verifies forward/backward correctness and cleanly benchmarks latency and peak extra VRAM (incl. grads) of fused Triton InfoNCE vs PyTorch eager and torch.compile (1x and 2x matmul).
