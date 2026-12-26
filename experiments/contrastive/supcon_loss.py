"""
Contrastive loss utilities for ResNet-50:
  - TwoCropTransform: produces two differently augmented views per image.
  - SupConLoss: Supervised Contrastive Loss (Khosla et al., 2020).
  - PairedViewInfoNCE: SimCLR/CLIP-style symmetric InfoNCE over two views,
    backed by either our fused Triton online-softmax kernel or PyTorch eager.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from experiments.contrastive.fused_infonce_triton import (
    fused_symmetric_infonce_loss,
    pytorch_symmetric_infonce_loss,
)


class TwoCropTransform:
    """Apply a stochastic augmentation twice to produce two views of an image."""

    def __init__(self, transform: transforms.Compose):
        self.transform = transform

    def __call__(self, x):
        return self.transform(x), self.transform(x)


def get_contrastive_train_transform(img_size: int = 224) -> TwoCropTransform:
    base = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.08)],
            p=0.7,
        ),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return TwoCropTransform(base)


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Learning loss.
    Expects:
        features: [B, n_views, D] L2-normalized embeddings
        labels:   [B] class indices
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError(f"Expected [B, n_views, D], got {features.shape}")

        device = features.device
        batch_size, n_views, _ = features.shape

        # Flatten views: [B * n_views, D]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        contrast_feature = F.normalize(contrast_feature.float(), dim=-1)

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)  # [B, B]
        mask = mask.repeat(n_views, n_views)  # [B*n_views, B*n_views]

        # Exclude self-contrast
        logits_mask = torch.ones_like(mask)
        logits_mask.fill_diagonal_(0.0)
        mask = mask * logits_mask

        # Compute temperature-scaled cosine similarity
        anchor_dot_contrast = torch.matmul(contrast_feature, contrast_feature.T) / self.temperature
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        pos_count = mask.sum(dim=1).clamp(min=1.0)
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / pos_count
        return -mean_log_prob_pos.mean()


class PairedViewInfoNCE(nn.Module):
    """
    Symmetric paired-view InfoNCE (SimCLR / CLIP-style).
    When use_triton=True, dispatches to the custom fused Triton online-softmax
    kernel (O(N) activation memory, no materialized N x N logits matrix).
    """

    def __init__(self, temperature: float = 0.07, use_triton: bool = True):
        super().__init__()
        self.temperature = temperature
        self.use_triton = use_triton

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        if self.use_triton and z1.is_cuda:
            return fused_symmetric_infonce_loss(z1, z2, temperature=self.temperature)
        return pytorch_symmetric_infonce_loss(z1, z2, temperature=self.temperature)
