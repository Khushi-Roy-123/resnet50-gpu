"""
Train lightweight ResNet-50 + Transformer CLIP-style multimodal alignment
using the custom fused Triton online-softmax symmetric InfoNCE kernel.

Initializes the image backbone from results/best_triton_infonce_model.pth
and evaluates zero-shot accuracy on STRICTLY UNSEEN text prompts.

Usage:
  python -m experiments.multimodal.train_clip
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from experiments.contrastive.fused_infonce_triton import fused_symmetric_infonce_loss
from experiments.multimodal.model import ResNet50CLIP
from experiments.multimodal.text_data import (
    CLASSES,
    TRAIN_PROMPTS,
    UNSEEN_EVAL_PROMPTS,
    SimpleSceneTokenizer,
    build_default_tokenizer,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ImageTextSceneDataset(Dataset):
    """Pairs each scene image with a randomly sampled training prompt for its class."""

    def __init__(self, image_folder: datasets.ImageFolder, indices: list[int], tokenizer: SimpleSceneTokenizer):
        self.image_folder = image_folder
        self.indices = indices
        self.tokenizer = tokenizer
        self.encoded_prompts = {
            cls_name: [tokenizer.encode(p) for p in TRAIN_PROMPTS[cls_name]]
            for cls_name in CLASSES
        }

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.image_folder[self.indices[idx]]
        cls_name = CLASSES[label]
        input_ids, attn_mask = random.choice(self.encoded_prompts[cls_name])
        return img, input_ids, attn_mask, label


@torch.no_grad()
def build_class_text_embeddings(
    model: ResNet50CLIP,
    tokenizer: SimpleSceneTokenizer,
    prompt_dict: dict[str, list[str]],
    device: str,
) -> torch.Tensor:
    """Computes L2-normalized mean text embedding per class from a prompt dict."""
    model.eval()
    cls_embs = []
    for cls_name in CLASSES:
        ids, mask = tokenizer.encode_batch(prompt_dict[cls_name])
        ids = ids.to(device)
        mask = mask.to(device)
        with autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            emb = model.encode_text(ids, mask)
        mean_emb = F.normalize(emb.float().mean(dim=0, keepdim=True), dim=-1)
        cls_embs.append(mean_emb)
    return torch.cat(cls_embs, dim=0)  # [num_classes, D]


@torch.no_grad()
def evaluate_zeroshot(
    model: ResNet50CLIP,
    loader: DataLoader,
    tokenizer: SimpleSceneTokenizer,
    prompt_dict: dict[str, list[str]],
    device: str,
) -> float:
    text_protos = build_class_text_embeddings(model, tokenizer, prompt_dict, device)  # [C, D]
    correct = 0
    total = 0
    model.eval()
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            img_emb = model.encode_image(imgs)
        logits = img_emb.float() @ text_protos.T
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / max(1, total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--visual-ckpt", default="results/best_triton_infonce_model.pth")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/best_clip_model.pth")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not Path(args.visual_ckpt).is_file():
        raise FileNotFoundError(
            f"Visual checkpoint not found: {args.visual_ckpt}. "
            "Run experiments.contrastive.train_supcon first."
        )

    tokenizer = build_default_tokenizer(max_len=16)
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    train_path = Path(args.data_dir) / "seg_train" / "seg_train"
    test_path = Path(args.data_dir) / "seg_test" / "seg_test"

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_folder = datasets.ImageFolder(str(train_path), transform=train_tf)
    val_folder = datasets.ImageFolder(str(train_path), transform=eval_tf)
    test_folder = datasets.ImageFolder(str(test_path), transform=eval_tf)

    g = torch.Generator().manual_seed(args.seed)
    ids = torch.randperm(len(train_folder), generator=g).tolist()
    cut = int(0.8 * len(ids))

    train_ds = ImageTextSceneDataset(train_folder, ids[:cut], tokenizer)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(Subset(val_folder, ids[cut:]), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_folder, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Pre-encode all training prompts grouped by class for live text prototype alignment
    proto_texts, proto_labels = [], []
    for cls_idx, cls_name in enumerate(CLASSES):
        for p in TRAIN_PROMPTS[cls_name]:
            proto_texts.append(p)
            proto_labels.append(cls_idx)
    all_proto_ids, all_proto_mask = tokenizer.encode_batch(proto_texts)
    all_proto_ids = all_proto_ids.to(device)
    all_proto_mask = all_proto_mask.to(device)
    proto_labels_t = torch.tensor(proto_labels, device=device)

    model = ResNet50CLIP(
        vocab_size=tokenizer.vocab_size,
        embed_dim=args.embed_dim,
        max_len=tokenizer.max_len,
        visual_ckpt_path=args.visual_ckpt,
    ).to(device)

    # Freeze ResNet-50 backbone; train visual projection + Transformer text encoder
    for p in model.visual_backbone.parameters():
        p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scaler = GradScaler("cuda", enabled=device == "cuda")

    best_unseen_val = 0.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history = []

    print(
        f"\nTraining ResNet50-CLIP alignment (Fused Triton InfoNCE) | "
        f"batch={args.batch_size} | epochs={args.epochs} | visual_ckpt={args.visual_ckpt}"
    )

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_items = 0
        t0 = time.perf_counter()

        for imgs, input_ids, attn_mask, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                img_emb, txt_emb = model(imgs, input_ids, attn_mask)

                # 1. Cross-modal symmetric InfoNCE via our custom fused Triton kernel
                loss_infonce = fused_symmetric_infonce_loss(
                    img_emb, txt_emb, temperature=args.temperature
                )

                # 2. Live class-level text prototype alignment (prevents false-negative collapse)
                all_txt_emb = model.encode_text(all_proto_ids, all_proto_mask)  # [P, D]
                cls_protos = []
                for c in range(len(CLASSES)):
                    cls_protos.append(F.normalize(all_txt_emb[proto_labels_t == c].mean(dim=0, keepdim=True), dim=-1))
                cls_protos_t = torch.cat(cls_protos, dim=0)  # [C, D]
                cls_logits = (img_emb @ cls_protos_t.T) / args.temperature
                loss_proto = F.cross_entropy(cls_logits, labels)

                loss = loss_proto + 0.25 * loss_infonce

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * labels.size(0)
            total_items += labels.size(0)

        sec = time.perf_counter() - t0
        val_seen = evaluate_zeroshot(model, val_loader, tokenizer, TRAIN_PROMPTS, device)
        val_unseen = evaluate_zeroshot(model, val_loader, tokenizer, UNSEEN_EVAL_PROMPTS, device)

        print(
            f"Epoch {epoch+1}/{args.epochs} | Loss: {total_loss/total_items:.4f} ({sec:.1f}s) | "
            f"Val Seen-Prompt Acc: {val_seen*100:.2f}% | Val Unseen-Prompt Acc: {val_unseen*100:.2f}%"
        )
        history.append({
            "epoch": epoch + 1,
            "train_loss": total_loss / total_items,
            "val_seen_prompt_acc": val_seen,
            "val_unseen_prompt_acc": val_unseen,
            "epoch_sec": sec,
        })

        if val_unseen >= best_unseen_val:
            best_unseen_val = val_unseen
            torch.save({
                "model_state_dict": model.state_dict(),
                "tokenizer": tokenizer.state_dict(),
                "embed_dim": args.embed_dim,
                "classes": list(CLASSES),
                "val_unseen_prompt_acc": val_unseen,
                "args": vars(args),
            }, out_path)

    # Final evaluation on test set with both seen and strictly unseen prompts
    ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_seen = evaluate_zeroshot(model, test_loader, tokenizer, TRAIN_PROMPTS, device)
    test_unseen = evaluate_zeroshot(model, test_loader, tokenizer, UNSEEN_EVAL_PROMPTS, device)
    peak_mem_mib = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0

    print(
        f"\nBest Test Zero-Shot Acc | Seen Prompts: {test_seen*100:.2f}% | "
        f"Unseen Prompts: {test_unseen*100:.2f}% | Peak VRAM: {peak_mem_mib:.1f} MiB"
    )

    summary_path = Path("results/clip_training_summary.json")
    summary_path.write_text(json.dumps({
        "args": vars(args),
        "best_val_unseen_prompt_acc": best_unseen_val,
        "test_seen_prompt_acc": test_seen,
        "test_unseen_prompt_acc": test_unseen,
        "peak_vram_mib": peak_mem_mib,
        "history": history,
    }, indent=2))
    print(f"Saved CLIP checkpoint to {out_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
