"""
Fine-tune ResNet-50 with hybrid Cross-Entropy + Contrastive Learning
(SupCon or paired-view InfoNCE using the custom fused Triton kernel).

Usage:
  python -m experiments.contrastive.train_supcon --loss triton_infonce
  python -m experiments.contrastive.train_supcon --loss supcon
  python -m experiments.contrastive.train_supcon --loss pytorch_infonce
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import ResNet50_Weights, resnet50

from experiments.contrastive.supcon_loss import (
    PairedViewInfoNCE,
    SupConLoss,
    get_contrastive_train_transform,
)
from src.data import EXPECTED_CLASSES


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ResNet50Contrastive(nn.Module):
    """ResNet-50 backbone with both a linear classifier head and a projection head."""

    def __init__(self, num_classes: int = 6, proj_dim: int = 128):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        feat_dim = backbone.fc.in_features  # 2048
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.classifier = nn.Linear(feat_dim, num_classes)
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, proj_dim),
        )

    def forward(self, x: torch.Tensor, return_proj: bool = False):
        feats = self.backbone(x)
        logits = self.classifier(feats)
        if not return_proj:
            return logits
        proj = F.normalize(self.projector(feats), dim=-1)
        return logits, proj


def build_loaders(data_dir: str, batch_size: int, seed: int = 42):
    train_path = Path(data_dir) / "seg_train" / "seg_train"
    test_path = Path(data_dir) / "seg_test" / "seg_test"
    if not train_path.is_dir() or not test_path.is_dir():
        raise FileNotFoundError(
            f"Dataset directories not found under {data_dir}. "
            "Expected seg_train/seg_train and seg_test/seg_test."
        )

    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_full = datasets.ImageFolder(str(train_path), transform=get_contrastive_train_transform(224))
    val_full = datasets.ImageFolder(str(train_path), transform=eval_tf)
    test_set = datasets.ImageFolder(str(test_path), transform=eval_tf)

    if tuple(train_full.classes) != EXPECTED_CLASSES:
        raise RuntimeError(f"Unexpected classes: {train_full.classes}")

    g = torch.Generator().manual_seed(seed)
    ids = torch.randperm(len(train_full), generator=g).tolist()
    cut = int(0.8 * len(ids))

    train_loader = DataLoader(
        Subset(train_full, ids[:cut]),
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        Subset(val_full, ids[cut:]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader, list(train_full.classes)


@torch.no_grad()
def evaluate(model: ResNet50Contrastive, loader: DataLoader, device: str, max_batches: int | None = None):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    ce = nn.CrossEntropyLoss()

    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(x, return_proj=False)
            loss = ce(logits, y)
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)

    return total_loss / max(1, total), correct / max(1, total)


def train_one_epoch(
    model: ResNet50Contrastive,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    contrastive_fn: nn.Module,
    loss_type: str,
    contrastive_weight: float,
    device: str,
    max_batches: int | None = None,
):
    model.train()
    ce = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    t0 = time.perf_counter()

    for i, ((x1, x2), y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x1 = x1.to(device, non_blocking=True)
        x2 = x2.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits1, z1 = model(x1, return_proj=True)
            logits2, z2 = model(x2, return_proj=True)

            loss_ce = 0.5 * (ce(logits1, y) + ce(logits2, y))
            if loss_type == "supcon":
                feats = torch.stack([z1, z2], dim=1)  # [B, 2, D]
                loss_con = contrastive_fn(feats, y)
            else:
                loss_con = contrastive_fn(z1, z2)

            loss = loss_ce + contrastive_weight * loss_con

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * y.size(0)
        correct += (logits1.argmax(1) == y).sum().item()
        total += y.size(0)

    elapsed = time.perf_counter() - t0
    return total_loss / max(1, total), correct / max(1, total), elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--loss", choices=["supcon", "triton_infonce", "pytorch_infonce"], default="triton_infonce")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-head", type=int, default=2)
    parser.add_argument("--epochs-fine", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--contrastive-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, default=None, help="Limit batches per epoch for smoke tests")
    parser.add_argument("--out", default="results/best_supcon_model.pth")
    parser.add_argument("--summary-out", default="results/contrastive_training_summary.json")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, test_loader, classes = build_loaders(
        args.data_dir, args.batch_size, seed=args.seed
    )

    model = ResNet50Contrastive(num_classes=len(classes), proj_dim=128).to(device)
    scaler = GradScaler("cuda", enabled=device == "cuda")

    if args.loss == "supcon":
        contrastive_fn = SupConLoss(temperature=args.temperature)
    elif args.loss == "triton_infonce":
        contrastive_fn = PairedViewInfoNCE(temperature=args.temperature, use_triton=True)
    else:
        contrastive_fn = PairedViewInfoNCE(temperature=args.temperature, use_triton=False)

    best_val_acc = 0.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history = []

    print(
        f"\nTraining ResNet-50 Contrastive ({args.loss}) | batch={args.batch_size} | "
        f"temp={args.temperature} | lambda={args.contrastive_weight}"
    )

    # Stage 1: Freeze backbone, train classifier + projector
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    for p in model.projector.parameters():
        p.requires_grad = True

    def run_stage(stage_name: str, epochs: int, lr: float):
        nonlocal best_val_acc
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

        for epoch in range(epochs):
            tr_loss, tr_acc, sec = train_one_epoch(
                model, train_loader, optimizer, scaler, contrastive_fn,
                args.loss, args.contrastive_weight, device, max_batches=args.max_batches,
            )
            va_loss, va_acc = evaluate(model, val_loader, device, max_batches=args.max_batches)
            print(
                f"{stage_name} | Epoch {epoch+1}/{epochs} | "
                f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} ({sec:.1f}s) | "
                f"Val Loss: {va_loss:.4f} Acc: {va_acc:.4f}"
            )
            history.append({
                "stage": stage_name, "epoch": epoch + 1,
                "train_loss": tr_loss, "train_acc": tr_acc,
                "val_loss": va_loss, "val_acc": va_acc, "epoch_sec": sec,
            })
            if va_acc >= best_val_acc:
                best_val_acc = va_acc
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "val_accuracy": best_val_acc,
                    "args": vars(args),
                }, out_path)

    if args.epochs_head > 0:
        run_stage("HEAD", args.epochs_head, lr=1e-3)

    # Stage 2: Unfreeze layer4 for joint contrastive + CE fine-tuning
    if args.epochs_fine > 0:
        for p in model.backbone.layer4.parameters():
            p.requires_grad = True
        run_stage("FINE-TUNE", args.epochs_fine, lr=1e-4)

    # Evaluate best checkpoint on test set
    ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    te_loss, te_acc = evaluate(model, test_loader, device, max_batches=args.max_batches)

    peak_mem_mib = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0
    print(f"\nBest Val Acc: {best_val_acc * 100:.2f}% | Test Acc: {te_acc * 100:.2f}% | Peak VRAM: {peak_mem_mib:.1f} MiB")

    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({
        "args": vars(args),
        "best_val_acc": best_val_acc,
        "test_acc": te_acc,
        "test_loss": te_loss,
        "peak_vram_mib": peak_mem_mib,
        "history": history,
    }, indent=2))
    print(f"Saved checkpoint to {out_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
