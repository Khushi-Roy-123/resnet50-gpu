"""
Fused Online-Softmax InfoNCE Loss in Triton (Forward + Backward).

FlashAttention-style tiled implementation that NEVER materializes the full
N x N similarity matrix in GPU HBM. Memory for saved activations drops from
O(N^2) to O(N).

Supports paired/cross-modal InfoNCE:
    Q: [N, D] query embeddings (e.g., view 1 or image embeddings)
    K: [N, D] key embeddings   (e.g., view 2 or text embeddings)
    positive pair for row i is (Q[i], K[i])

Note:
    Input embeddings should be L2-normalized if cosine similarity is desired.
    Computes in FP32 accumulation for numerical stability with FP16/BF16/FP32 inputs.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _infonce_fwd_kernel(
    Q_ptr,
    K_ptr,
    LSE_ptr,
    LOSS_ptr,
    N,
    D: tl.constexpr,
    stride_qm,
    stride_qd,
    stride_km,
    stride_kd,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Computes row-wise log-sum-exp and InfoNCE loss:
        loss[i] = log(sum_j exp(scale * dot(Q[i], K[j]))) - scale * dot(Q[i], K[i])
    """
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < N

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    # Load Q tile [BLOCK_M, BLOCK_D]
    q_ptrs = Q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    # Online softmax accumulators (FP32)
    m_i = tl.full([BLOCK_M], value=-float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    pos_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    for start_n in range(0, N, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        # Load K tile [BLOCK_N, BLOCK_D]
        k_ptrs = K_ptr + offs_n[:, None] * stride_km + offs_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

        # Compute similarity tile [BLOCK_M, BLOCK_N] in FP32
        logits = tl.dot(q, tl.trans(k)).to(tl.float32) * scale

        # Mask out-of-bounds columns with -inf
        logits = tl.where(mask_n[None, :], logits, -float("inf"))

        # Capture positive diagonal logits where offs_m == offs_n
        diag_mask = (offs_m[:, None] == offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
        pos_i += tl.sum(tl.where(diag_mask, logits, 0.0), axis=1)

        # Online LSE update
        m_ij = tl.max(logits, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(logits - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    lse = m_i + tl.log(l_i)
    loss = lse - pos_i

    tl.store(LSE_ptr + offs_m, lse, mask=mask_m)
    tl.store(LOSS_ptr + offs_m, loss, mask=mask_m)


@triton.jit
def _infonce_bwd_dq_kernel(
    Q_ptr,
    K_ptr,
    LSE_ptr,
    dL_ptr,
    dQ_ptr,
    N,
    D: tl.constexpr,
    stride_qm,
    stride_qd,
    stride_km,
    stride_kd,
    stride_dqm,
    stride_dqd,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Computes dQ[i] = scale * sum_j dL[i] * (softmax(S_i)_j - delta_ij) * K[j]
    """
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < N

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    q_ptrs = Q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    lse = tl.load(LSE_ptr + offs_m, mask=mask_m, other=0.0)
    dl = tl.load(dL_ptr + offs_m, mask=mask_m, other=0.0)

    dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for start_n in range(0, N, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        k_ptrs = K_ptr + offs_n[:, None] * stride_km + offs_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

        logits = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        probs = tl.exp(logits - lse[:, None])
        probs = tl.where(mask_n[None, :], probs, 0.0)

        # Subtract 1 on positive diagonal (i == j)
        diag_mask = (offs_m[:, None] == offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
        dS = (probs - tl.where(diag_mask, 1.0, 0.0)) * dl[:, None]

        dq_acc += tl.dot(dS.to(k.dtype), k).to(tl.float32)

    dq_out = dq_acc * scale
    dq_ptrs = dQ_ptr + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd
    tl.store(dq_ptrs, dq_out, mask=mask_m[:, None] & mask_d[None, :])


@triton.jit
def _infonce_bwd_dk_kernel(
    Q_ptr,
    K_ptr,
    LSE_ptr,
    dL_ptr,
    dK_ptr,
    N,
    D: tl.constexpr,
    stride_qm,
    stride_qd,
    stride_km,
    stride_kd,
    stride_dkm,
    stride_dkd,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Computes dK[j] = scale * sum_i dL[i] * (softmax(S_i)_j - delta_ij) * Q[i]
    """
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    k_ptrs = K_ptr + offs_n[:, None] * stride_km + offs_d[None, :] * stride_kd
    k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

    dk_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    for start_m in range(0, N, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < N

        q_ptrs = Q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

        lse = tl.load(LSE_ptr + offs_m, mask=mask_m, other=0.0)
        dl = tl.load(dL_ptr + offs_m, mask=mask_m, other=0.0)

        # logits_T: [BLOCK_N, BLOCK_M] where entry (j, i) = scale * dot(K[j], Q[i])
        logits_t = tl.dot(k, tl.trans(q)).to(tl.float32) * scale
        probs_t = tl.exp(logits_t - lse[None, :])
        probs_t = tl.where(mask_m[None, :], probs_t, 0.0)

        diag_mask = (offs_n[:, None] == offs_m[None, :]) & mask_n[:, None] & mask_m[None, :]
        dS_t = (probs_t - tl.where(diag_mask, 1.0, 0.0)) * dl[None, :]

        dk_acc += tl.dot(dS_t.to(q.dtype), q).to(tl.float32)

    dk_out = dk_acc * scale
    dk_ptrs = dK_ptr + offs_n[:, None] * stride_dkm + offs_d[None, :] * stride_dkd
    tl.store(dk_ptrs, dk_out, mask=mask_n[:, None] & mask_d[None, :])


class _FusedInfoNCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, temperature: float):
        assert q.is_cuda and k.is_cuda, "Fused InfoNCE requires CUDA tensors"
        assert q.shape == k.shape and q.ndim == 2, f"Expected matching 2D tensors, got {q.shape} and {k.shape}"

        q_c = q.contiguous()
        k_c = k.contiguous()
        N, D = q_c.shape
        scale = float(1.0 / temperature)

        BLOCK_D = triton.next_power_of_2(D)
        if BLOCK_D > 512:
            raise ValueError(f"Embedding dim D={D} exceeds current single-tile limit (512).")

        BLOCK_M = 64 if (N >= 64 and BLOCK_D <= 128) else (32 if N >= 32 else max(16, triton.next_power_of_2(N)))
        BLOCK_N = 64 if (N >= 64 and BLOCK_D <= 128) else (32 if N >= 32 else max(16, triton.next_power_of_2(N)))
        num_stages = 2 if BLOCK_D <= 256 else 1

        lse = torch.empty((N,), device=q_c.device, dtype=torch.float32)
        losses = torch.empty((N,), device=q_c.device, dtype=torch.float32)

        grid = (triton.cdiv(N, BLOCK_M),)
        _infonce_fwd_kernel[grid](
            q_c,
            k_c,
            lse,
            losses,
            N,
            D,
            q_c.stride(0),
            q_c.stride(1),
            k_c.stride(0),
            k_c.stride(1),
            scale,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            num_stages=num_stages,
        )

        ctx.save_for_backward(q_c, k_c, lse)
        ctx.scale = scale
        ctx.block_m = BLOCK_M
        ctx.block_n = BLOCK_N
        ctx.block_d = BLOCK_D
        ctx.num_stages = num_stages
        return losses.mean()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q_c, k_c, lse = ctx.saved_tensors
        N, D = q_c.shape
        scale = ctx.scale
        BLOCK_M = ctx.block_m
        BLOCK_N = ctx.block_n
        BLOCK_D = ctx.block_d
        num_stages = ctx.num_stages

        # dL_i = grad_output / N for every sample i
        dl = torch.full((N,), float(grad_output.item()) / N, device=q_c.device, dtype=torch.float32)

        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)

        grid_m = (triton.cdiv(N, BLOCK_M),)
        _infonce_bwd_dq_kernel[grid_m](
            q_c,
            k_c,
            lse,
            dl,
            dq,
            N,
            D,
            q_c.stride(0),
            q_c.stride(1),
            k_c.stride(0),
            k_c.stride(1),
            dq.stride(0),
            dq.stride(1),
            scale,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            num_stages=num_stages,
        )

        grid_n = (triton.cdiv(N, BLOCK_N),)
        _infonce_bwd_dk_kernel[grid_n](
            q_c,
            k_c,
            lse,
            dl,
            dk,
            N,
            D,
            q_c.stride(0),
            q_c.stride(1),
            k_c.stride(0),
            k_c.stride(1),
            dk.stride(0),
            dk.stride(1),
            scale,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            num_stages=num_stages,
        )

        return dq, dk, None


def fused_infonce_loss(q: torch.Tensor, k: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """One-directional paired InfoNCE loss using fused online-softmax Triton kernels."""
    return _FusedInfoNCEFn.apply(q, k, temperature)


def fused_symmetric_infonce_loss(
    q: torch.Tensor,
    k: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric CLIP-style / paired InfoNCE loss: 0.5 * (L(Q->K) + L(K->Q))."""
    return 0.5 * (
        _FusedInfoNCEFn.apply(q, k, temperature)
        + _FusedInfoNCEFn.apply(k, q, temperature)
    )


def pytorch_infonce_loss(q: torch.Tensor, k: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Reference PyTorch one-directional InfoNCE loss (materializes full N x N logits)."""
    logits = (q @ k.T).float() / temperature
    labels = torch.arange(q.shape[0], device=q.device)
    return torch.nn.functional.cross_entropy(logits, labels)


def pytorch_symmetric_infonce_loss(
    q: torch.Tensor,
    k: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Reference PyTorch symmetric InfoNCE loss."""
    return 0.5 * (
        pytorch_infonce_loss(q, k, temperature)
        + pytorch_infonce_loss(k, q, temperature)
    )
