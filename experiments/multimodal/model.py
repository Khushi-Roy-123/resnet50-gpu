"""
Lightweight CLIP-style Multimodal Model:
  - Image Encoder: Fine-tuned ResNet-50 backbone (2048-d) -> MLP projection -> D-dim L2-norm
  - Text Encoder:  Token Embedding + Pos Embedding + 2-layer Transformer -> masked mean pool -> MLP -> D-dim L2-norm
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50

from experiments.contrastive.train_supcon import ResNet50Contrastive


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TextTransformerEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        d_model: int = 192,
        nhead: int = 4,
        num_layers: int = 2,
        max_len: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, embed_dim),
        )

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """
        input_ids: [B, L]
        attn_mask: [B, L] bool (True for valid tokens, False for pad)
        """
        x = self.pos_enc(self.token_emb(input_ids))
        key_padding_mask = ~attn_mask  # Transformer expects True for pads
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x)

        # Masked mean pooling
        mask_f = attn_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return F.normalize(self.proj(pooled), dim=-1)


class ResNet50CLIP(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        max_len: int = 16,
        visual_ckpt_path: str | None = None,
    ):
        super().__init__()
        if visual_ckpt_path is not None:
            src_model = ResNet50Contrastive(num_classes=6, proj_dim=128)
            ckpt = torch.load(visual_ckpt_path, map_location="cpu", weights_only=False)
            src_model.load_state_dict(ckpt["model_state_dict"])
            self.visual_backbone = src_model.backbone
        else:
            backbone = resnet50(weights=None)
            backbone.fc = nn.Identity()
            self.visual_backbone = backbone

        self.visual_proj = nn.Sequential(
            nn.Linear(2048, 256),
            nn.GELU(),
            nn.Linear(256, embed_dim),
        )
        self.text_encoder = TextTransformerEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            max_len=max_len,
        )

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.visual_backbone(images)
        return F.normalize(self.visual_proj(feats), dim=-1)

    def encode_text(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        return self.text_encoder(input_ids, attn_mask)

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attn_mask: torch.Tensor):
        img_emb = self.encode_image(images)
        txt_emb = self.encode_text(input_ids, attn_mask)
        return img_emb, txt_emb
