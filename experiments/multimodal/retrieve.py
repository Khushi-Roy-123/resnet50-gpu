"""
Text-to-Image Retrieval over all 7,301 unlabeled images in data/seg_pred/seg_pred/
using the trained ResNet50-CLIP multimodal checkpoint.

Saves:
  - results/clip_retrieval_results.json
  - results/clip_retrieval_report.md
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from experiments.multimodal.model import ResNet50CLIP
from experiments.multimodal.text_data import (
    CLASSES,
    RETRIEVAL_QUERIES,
    SimpleSceneTokenizer,
    UNSEEN_EVAL_PROMPTS,
)


class UnlabeledImageDataset(Dataset):
    def __init__(self, folder: Path, transform):
        self.paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            return self.transform(img), str(path)


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = Path("results/best_clip_model.pth")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run train_clip.py first.")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    tokenizer = SimpleSceneTokenizer.from_state_dict(ckpt["tokenizer"])

    model = ResNet50CLIP(
        vocab_size=tokenizer.vocab_size,
        embed_dim=ckpt["embed_dim"],
        max_len=tokenizer.max_len,
        visual_ckpt_path=None,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pred_dir = Path("data/seg_pred/seg_pred")
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = UnlabeledImageDataset(pred_dir, tf)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    print(f"Encoding {len(ds)} unlabeled images from {pred_dir}...")
    t0 = time.perf_counter()
    all_embs = []
    all_paths = []
    for imgs, paths in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            emb = model.encode_image(imgs)
        all_embs.append(emb.float())
        all_paths.extend(paths)
    img_matrix = torch.cat(all_embs, dim=0)  # [N, D] on GPU
    torch.cuda.synchronize()
    encode_sec = time.perf_counter() - t0
    print(f"Encoded {len(all_paths)} images in {encode_sec:.2f}s ({len(all_paths)/encode_sec:.1f} img/s)")

    # Encode queries and retrieve top-5 images per query
    query_ids, query_mask = tokenizer.encode_batch(RETRIEVAL_QUERIES)
    query_ids = query_ids.to(device)
    query_mask = query_mask.to(device)

    torch.cuda.synchronize()
    t_q = time.perf_counter()
    with autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
        q_embs = model.encode_text(query_ids, query_mask)
    sims = q_embs.float() @ img_matrix.T  # [Q, N]
    top_scores, top_indices = torch.topk(sims, k=5, dim=1)
    torch.cuda.synchronize()
    query_ms = (time.perf_counter() - t_q) * 1000.0

    # Also compute predicted class distribution across all 7,301 unlabeled images via unseen prompts
    cls_embs = []
    for cls_name in CLASSES:
        c_ids, c_mask = tokenizer.encode_batch(UNSEEN_EVAL_PROMPTS[cls_name])
        with autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            e = model.encode_text(c_ids.to(device), c_mask.to(device))
        cls_embs.append(F.normalize(e.float().mean(dim=0, keepdim=True), dim=-1))
    cls_protos = torch.cat(cls_embs, dim=0)
    pred_cls = (img_matrix @ cls_protos.T).argmax(dim=1).cpu().tolist()
    cls_counts = {c: pred_cls.count(i) for i, c in enumerate(CLASSES)}

    results = []
    print(f"\n=== Text-to-Image Retrieval over {len(all_paths)} Unlabeled Images ({query_ms:.2f} ms total) ===")
    for qi, query in enumerate(RETRIEVAL_QUERIES):
        hits = [
            {"rank": r + 1, "path": all_paths[top_indices[qi, r].item()], "cosine_sim": round(top_scores[qi, r].item(), 4)}
            for r in range(5)
        ]
        results.append({"query": query, "top_5": hits})
        print(f"\nQuery: \"{query}\"")
        for h in hits:
            print(f"  #{h['rank']}  sim={h['cosine_sim']:.4f}  {h['path']}")

    print("\nZero-shot predicted distribution on seg_pred/:", cls_counts)

    out_json = Path("results/clip_retrieval_results.json")
    out_json.write_text(json.dumps({
        "num_indexed_images": len(all_paths),
        "encode_sec": round(encode_sec, 3),
        "encode_img_per_sec": round(len(all_paths) / encode_sec, 1),
        "batch_query_ms": round(query_ms, 3),
        "unlabeled_class_distribution": cls_counts,
        "queries": results,
    }, indent=2))

    md_lines = [
        "# Multimodal ResNet50-CLIP Retrieval Report",
        "",
        f"- Indexed unlabeled images (`data/seg_pred/seg_pred/`): **{len(all_paths)}**",
        f"- Image encoding speed: **{len(all_paths)/encode_sec:.1f} img/s** ({encode_sec:.2f}s total)",
        f"- Batched query time ({len(RETRIEVAL_QUERIES)} text queries vs {len(all_paths)} images): **{query_ms:.2f} ms**",
        "",
        "## Zero-Shot Predicted Class Distribution (`seg_pred/`)",
        "",
        "| Class | Predicted Count |",
        "|---|---:|",
    ]
    for c, cnt in cls_counts.items():
        md_lines.append(f"| {c} | {cnt} |")
    md_lines.append("")
    md_lines.append("## Top-5 Text-to-Image Retrieval Results")
    for r in results:
        md_lines.append(f"\n### Query: \"{r['query']}\"")
        for h in r["top_5"]:
            md_lines.append(f"- #{h['rank']} (`sim={h['cosine_sim']:.4f}`): `{h['path']}`")
    md_lines.append("")
    out_md = Path("results/clip_retrieval_report.md")
    out_md.write_text("\n".join(md_lines))
    print(f"\nSaved retrieval results to {out_json} and {out_md}")


if __name__ == "__main__":
    main()
