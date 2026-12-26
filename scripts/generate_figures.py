"""
Generate publication-quality PNG charts for all ResNet-50 optimization,
profiling, custom Triton InfoNCE, contrastive training, and multimodal CLIP results.

Uses Pillow (2x supersampled anti-aliasing) + NumPy + pandas — zero extra dependencies.
Outputs saved to results/figures/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("results/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 2x supersampling for crisp anti-aliased lines and curves
SS = 2

# Fonts (fallback gracefully if a specific weight is missing)
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")
def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for name in candidates:
        p = FONT_DIR / name
        if p.exists():
            return ImageFont.truetype(str(p), size * SS)
    return ImageFont.load_default()

F_TITLE = _load_font(["LiberationSans-Bold.ttf", "LiberationSansNarrow-Bold.ttf", "LiberationMono-Bold.ttf"], 26)
F_SUB = _load_font(["LiberationSans-Regular.ttf", "LiberationSerif-Regular.ttf", "LiberationMono-Regular.ttf"], 15)
F_PANEL = _load_font(["LiberationSans-Bold.ttf", "LiberationSansNarrow-Bold.ttf", "LiberationMono-Bold.ttf"], 18)
F_AXIS = _load_font(["LiberationSans-Bold.ttf", "LiberationSansNarrow-Bold.ttf", "LiberationMono-Bold.ttf"], 14)
F_TICK = _load_font(["LiberationSans-Regular.ttf", "LiberationSerif-Regular.ttf", "LiberationMono-Regular.ttf"], 12)
F_VAL = _load_font(["LiberationSans-Bold.ttf", "LiberationSansNarrow-Bold.ttf", "LiberationMono-Bold.ttf"], 11)
F_LEG = _load_font(["LiberationSans-Regular.ttf", "LiberationSerif-Regular.ttf", "LiberationMono-Regular.ttf"], 13)
F_NOTE = _load_font(["LiberationSans-Italic.ttf", "LiberationSans-Regular.ttf", "LiberationMono-Regular.ttf"], 12)

# Palette (modern GitHub-friendly light theme)
BG = (255, 255, 255)
TEXT = (17, 24, 39)
MUTED = (107, 114, 128)
GRID = (229, 231, 235)
AXIS_LINE = (156, 163, 175)
CARD = (249, 250, 251)

BLUE = (37, 99, 235)
INDIGO = (79, 70, 229)
EMERALD = (5, 150, 105)
AMBER = (217, 119, 6)
RED = (220, 38, 38)
SLATE = (100, 116, 139)
TEAL = (13, 148, 136)
PURPLE = (124, 58, 237)


def new_canvas(w: int, h: int, title: str, subtitle: str = ""):
    img = Image.new("RGB", (w * SS, h * SS), BG)
    d = ImageDraw.Draw(img)
    d.text((52 * SS, 26 * SS), title, fill=TEXT, font=F_TITLE)
    if subtitle:
        d.text((52 * SS, 60 * SS), subtitle, fill=MUTED, font=F_SUB)
    # Subtle top accent bar
    d.rectangle([0, 0, w * SS, 6 * SS], fill=BLUE)
    return img, d


def save_fig(img: Image.Image, filename: str):
    w, h = img.size
    final = img.resize((w // SS, h // SS), Image.Resampling.LANCZOS)
    out = OUT_DIR / filename
    final.save(out, "PNG", optimize=True)
    print(f"Saved {out} ({final.size[0]}x{final.size[1]})")


def text_size(d: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    bbox = d.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_centered_text(d: ImageDraw.ImageDraw, x: float, y: float, text: str, font, fill=TEXT):
    tw, th = text_size(d, text, font)
    d.text((x - tw / 2, y - th / 2), text, fill=fill, font=font)


def draw_right_text(d: ImageDraw.ImageDraw, x: float, y: float, text: str, font, fill=TEXT):
    tw, th = text_size(d, text, font)
    d.text((x - tw, y - th / 2), text, fill=fill, font=font)


def draw_legend_row(d: ImageDraw.ImageDraw, x0: float, y: float, items: list[tuple[str, tuple]], gap: int = 24):
    cx = x0 * SS
    cy = y * SS
    for label, color in items:
        d.rounded_rectangle([cx, cy - 6 * SS, cx + 16 * SS, cy + 6 * SS], radius=3 * SS, fill=color)
        cx += 22 * SS
        d.text((cx, cy - 8 * SS), label, fill=TEXT, font=F_LEG)
        tw, _ = text_size(d, label, F_LEG)
        cx += tw + gap * SS


def nice_max(val: float) -> float:
    if val <= 0:
        return 1.0
    exp = 10 ** math.floor(math.log10(val))
    frac = val / exp
    if frac <= 1.2:
        return 1.2 * exp
    if frac <= 1.5:
        return 1.5 * exp
    if frac <= 2.0:
        return 2.0 * exp
    if frac <= 2.5:
        return 2.5 * exp
    if frac <= 3.0:
        return 3.0 * exp
    if frac <= 4.0:
        return 4.0 * exp
    if frac <= 5.0:
        return 5.0 * exp
    if frac <= 6.0:
        return 6.0 * exp
    if frac <= 8.0:
        return 8.0 * exp
    return 10.0 * exp


def draw_grouped_bars(
    d: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    categories: list[str],
    series: list[tuple[str, list[float], tuple]],
    y_label: str,
    y_max: float | None = None,
    fmt: str = "{:.0f}",
    n_ticks: int = 5,
    log_y: bool = False,
):
    x0, y0, x1, y1 = [v * SS for v in rect]
    w, h = x1 - x0, y1 - y0

    all_vals = [v for _, vs, _ in series for v in vs if v is not None and v > 0]
    if log_y:
        ymin = 10 ** math.floor(math.log10(min(all_vals)))
        ymax = 10 ** math.ceil(math.log10(max(all_vals)))
        def map_y(v):
            lv = (math.log10(max(v, ymin)) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin))
            return y1 - lv * h
        tick_vals = [10 ** p for p in range(int(math.log10(ymin)), int(math.log10(ymax)) + 1)]
    else:
        ymax = y_max if y_max is not None else nice_max(max(all_vals) * 1.12)
        def map_y(v):
            return y1 - (v / ymax) * h
        tick_vals = [ymax * i / n_ticks for i in range(n_ticks + 1)]

    # Background & gridlines
    d.rectangle([x0, y0, x1, y1], fill=CARD)
    for tv in tick_vals:
        py = map_y(tv)
        d.line([(x0, py), (x1, py)], fill=GRID, width=1 * SS)
        lbl = f"{tv:g}" if log_y else (f"{tv:.0f}" if ymax >= 10 else f"{tv:.1f}")
        draw_right_text(d, x0 - 10 * SS, py, lbl, F_TICK, MUTED)

    d.line([(x0, y0), (x0, y1)], fill=AXIS_LINE, width=2 * SS)
    d.line([(x0, y1), (x1, y1)], fill=AXIS_LINE, width=2 * SS)

    n_cat = len(categories)
    n_ser = len(series)
    group_w = w / n_cat
    inner_w = group_w * 0.78
    bar_w = inner_w / n_ser
    pad_x = (group_w - inner_w) / 2

    for ci, cat in enumerate(categories):
        gx = x0 + ci * group_w + pad_x
        for si, (_, vals, color) in enumerate(series):
            val = vals[ci]
            if val is None or val <= 0:
                continue
            bx0 = gx + si * bar_w + 2 * SS
            bx1 = gx + (si + 1) * bar_w - 2 * SS
            by0 = map_y(val)
            d.rounded_rectangle([bx0, by0, bx1, y1], radius=3 * SS, fill=color)
            lbl = fmt.format(val)
            draw_centered_text(d, (bx0 + bx1) / 2, by0 - 10 * SS, lbl, F_VAL, TEXT)
        draw_centered_text(d, x0 + (ci + 0.5) * group_w, y1 + 18 * SS, cat, F_TICK, TEXT)

    # Y label (horizontal above top-left for clean readability)
    d.text((x0, y0 - 26 * SS), y_label, fill=AXIS_LINE if False else TEXT, font=F_AXIS)


def draw_line_chart(
    d: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    x_vals: list[float],
    series: list[tuple[str, list[float], tuple]],
    x_label: str,
    y_label: str,
    x_tick_labels: list[str] | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
    n_y_ticks: int = 5,
    log_y: bool = False,
    h_ref: tuple[float, str, tuple] | None = None,
    h_ref_pos: str = "left_above",
):
    x0, y0, x1, y1 = [v * SS for v in rect]
    w, h = x1 - x0, y1 - y0

    all_y = [v for _, ys, _ in series for v in ys if v is not None]
    if h_ref is not None:
        all_y.append(h_ref[0])

    xmin, xmax = min(x_vals), max(x_vals)
    if xmax == xmin:
        xmax = xmin + 1

    def map_x(xv):
        return x0 + ((xv - xmin) / (xmax - xmin)) * w

    if log_y:
        ymin = 10 ** math.floor(math.log10(max(min(all_y), 1e-4)))
        ymax = 10 ** math.ceil(math.log10(max(all_y)))
        def map_y(yv):
            lv = (math.log10(max(yv, ymin)) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin))
            return y1 - lv * h
        y_ticks = [10 ** p for p in range(int(math.log10(ymin)), int(math.log10(ymax)) + 1)]
    else:
        ymin = y_min if y_min is not None else min(0.0, min(all_y))
        ymax = y_max if y_max is not None else nice_max(max(all_y) * 1.08)
        def map_y(yv):
            return y1 - ((yv - ymin) / (ymax - ymin)) * h
        y_ticks = [ymin + (ymax - ymin) * i / n_y_ticks for i in range(n_y_ticks + 1)]

    d.rectangle([x0, y0, x1, y1], fill=CARD)
    for yv in y_ticks:
        py = map_y(yv)
        d.line([(x0, py), (x1, py)], fill=GRID, width=1 * SS)
        lbl = f"{yv:g}" if log_y else (f"{yv:.0f}" if (ymax - ymin) >= 15 else f"{yv:.1f}")
        draw_right_text(d, x0 - 10 * SS, py, lbl, F_TICK, MUTED)

    for i, xv in enumerate(x_vals):
        px = map_x(xv)
        d.line([(px, y0), (px, y1)], fill=GRID, width=1 * SS)
        lbl = x_tick_labels[i] if x_tick_labels else f"{xv:g}"
        draw_centered_text(d, px, y1 + 18 * SS, lbl, F_TICK, TEXT)

    d.line([(x0, y0), (x0, y1)], fill=AXIS_LINE, width=2 * SS)
    d.line([(x0, y1), (x1, y1)], fill=AXIS_LINE, width=2 * SS)

    # Optional horizontal reference line (dashed)
    if h_ref is not None:
        ry, rlbl, rcol = h_ref
        py = map_y(ry)
        dash = 10 * SS
        cx = x0
        while cx < x1:
            d.line([(cx, py), (min(cx + dash, x1), py)], fill=rcol, width=2 * SS)
            cx += 2 * dash
        tw, _ = text_size(d, rlbl, F_VAL)
        if h_ref_pos == "left_above":
            d.text((x0 + 8 * SS, py - 18 * SS), rlbl, fill=rcol, font=F_VAL)
        elif h_ref_pos == "left_below":
            d.text((x0 + 8 * SS, py + 6 * SS), rlbl, fill=rcol, font=F_VAL)
        else:
            d.text((x1 - tw - 6 * SS, py - 18 * SS), rlbl, fill=rcol, font=F_VAL)

    for _, ys, color in series:
        pts = [(map_x(x_vals[i]), map_y(ys[i])) for i in range(len(x_vals)) if ys[i] is not None]
        if len(pts) >= 2:
            d.line(pts, fill=color, width=3 * SS, joint="curve")
        for px, py in pts:
            r = 5 * SS
            d.ellipse([px - r, py - r, px + r, py + r], fill=color, outline=BG, width=2 * SS)

    d.text((x0, y0 - 26 * SS), y_label, fill=TEXT, font=F_AXIS)
    draw_centered_text(d, (x0 + x1) / 2, y1 + 42 * SS, x_label, F_AXIS, TEXT)


# ============================================================
# Figure 1: Canonical ResNet-50 Throughput vs Batch Size
# ============================================================
def fig1_throughput():
    df = pd.read_csv("results/final_benchmark_summary.csv")
    batches = [1, 8, 16, 32]
    cats = [f"Batch {b}" for b in batches]
    configs = [
        ("fp32_eager_nchw", "FP32 eager NCHW", SLATE),
        ("fp16_eager_nchw", "FP16 eager NCHW", AMBER),
        ("fp16_eager_channels_last", "FP16 eager NHWC", TEAL),
        ("fp16_compiled_nchw", "FP16 compiled NCHW", BLUE),
        ("fp16_compiled_channels_last", "FP16 compiled NHWC", EMERALD),
    ]
    series = []
    for key, label, color in configs:
        sub = df[df["configuration"] == key].set_index("batch_size")
        series.append((label, [float(sub.loc[b, "throughput_images_per_sec"]) for b in batches], color))

    img, d = new_canvas(
        1180, 620,
        "ResNet-50 Inference Throughput Across Optimization Configurations",
        "NVIDIA RTX 5050 Laptop (Blackwell, sm_120) | 5 runs x 100 CUDA Graph replays | PyTorch 2.15 + CUDA 13.2",
    )
    draw_legend_row(d, 52, 102, [(lbl, col) for lbl, _, col in series], gap=22)
    draw_grouped_bars(d, (82, 160, 1130, 540), cats, series, "Throughput (images/s)", y_max=1450, fmt="{:.0f}")
    d.text((52 * SS, 582 * SS), "Best measured: 1,212 img/s (FP16 compiled channels-last, batch 8)  |  Validation accuracy drop: 0.036 pp (99.96% FP32 agreement)", fill=MUTED, font=F_NOTE)
    save_fig(img, "01_throughput_vs_batch.png")


# ============================================================
# Figure 2: Latency & Speedup vs FP32 Baseline
# ============================================================
def fig2_latency_speedup():
    df = pd.read_csv("results/final_benchmark_summary.csv")
    batches = [1, 8, 16, 32]
    cats = [f"Batch {b}" for b in batches]
    base = df[df["configuration"] == "fp32_eager_nchw"].set_index("batch_size")

    configs = [
        ("fp16_eager_nchw", "FP16 eager NCHW", AMBER),
        ("fp16_eager_channels_last", "FP16 eager NHWC", TEAL),
        ("fp16_compiled_nchw", "FP16 compiled NCHW", BLUE),
        ("fp16_compiled_channels_last", "FP16 compiled NHWC", EMERALD),
    ]
    speedup_series = []
    latency_series = [("FP32 eager NCHW", [float(base.loc[b, "latency_mean_ms"]) for b in batches], SLATE)]
    for key, label, color in configs:
        sub = df[df["configuration"] == key].set_index("batch_size")
        speedup_series.append((label, [float(base.loc[b, "latency_mean_ms"] / sub.loc[b, "latency_mean_ms"]) for b in batches], color))
        latency_series.append((label, [float(sub.loc[b, "latency_mean_ms"]) for b in batches], color))

    img, d = new_canvas(
        1320, 620,
        "ResNet-50 Mean Latency & Combined Speedup vs. FP32 Eager Baseline",
        "Lower latency is better (left, log scale)  |  Higher speedup is better (right)",
    )
    draw_legend_row(d, 52, 102, [(lbl, col) for lbl, _, col in latency_series], gap=22)
    draw_grouped_bars(d, (80, 165, 640, 540), cats, latency_series, "Mean Latency (ms, log scale)", fmt="{:.1f}", log_y=True)
    draw_grouped_bars(d, (720, 165, 1270, 540), cats, speedup_series, "Speedup vs. FP32 Eager (x)", y_max=9.0, fmt="{:.2f}x")
    d.text((52 * SS, 582 * SS), "Combined configuration speedup reaches 7.71x at batch 1 and 4.77x at batch 8 relative to FP32 eager NCHW.", fill=MUTED, font=F_NOTE)
    save_fig(img, "02_latency_and_speedup.png")


# ============================================================
# Figure 3: Batch Scaling Trade-off (Throughput & P50/P95 Latency)
# ============================================================
def fig3_batch_scaling():
    df = pd.read_csv("results/batch_scaling_summary.csv")
    comp = df[df["configuration"] == "compiled"].sort_values("batch_size")
    eager = df[df["configuration"] == "eager"].sort_values("batch_size")

    img, d = new_canvas(
        1280, 600,
        "Batch-Size Scaling: Sustained Throughput & Tail Latency (FP16, Channels-Last)",
        "Compiled scales smoothly from batch 1 to 64 (peaks at 1,144 img/s at batch 32; 500 replays per point)",
    )
    draw_legend_row(d, 52, 102, [("Compiled throughput / P50", BLUE), ("Eager throughput / P50", AMBER), ("Compiled P95", RED)], gap=26)

    # Left: Throughput vs Batch
    x_comp = list(range(len(comp)))
    x_labels = [str(int(b)) for b in comp["batch_size"]]
    eager_map = dict(zip(eager["batch_size"], eager["sustained_throughput_mean_images_per_sec"]))
    eager_y = [float(eager_map[b]) if b in eager_map else None for b in comp["batch_size"]]
    draw_line_chart(
        d, (82, 165, 615, 510),
        x_comp,
        [
            ("Compiled", [float(v) for v in comp["sustained_throughput_mean_images_per_sec"]], BLUE),
            ("Eager", eager_y, AMBER),
        ],
        "Batch Size", "Sustained Throughput (images/s)", x_tick_labels=x_labels, y_min=0, y_max=1350,
    )

    # Right: Latency P50 & P95 vs Batch
    eager_p50_map = dict(zip(eager["batch_size"], eager["latency_p50_ms"]))
    eager_p50_y = [float(eager_p50_map[b]) if b in eager_p50_map else None for b in comp["batch_size"]]
    draw_line_chart(
        d, (715, 165, 1230, 510),
        x_comp,
        [
            ("Compiled P50", [float(v) for v in comp["latency_p50_ms"]], BLUE),
            ("Compiled P95", [float(v) for v in comp["latency_p95_ms"]], RED),
            ("Eager P50", eager_p50_y, AMBER),
        ],
        "Batch Size", "Latency (ms)", x_tick_labels=x_labels, y_min=0, y_max=75,
    )
    save_fig(img, "03_batch_scaling_tradeoff.png")


# ============================================================
# Figure 4: GPU Utilization & Peak Memory (Compiled Bottleneck)
# ============================================================
def fig4_gpu_bottleneck():
    df = pd.read_csv("results/gpu_bottleneck_batch_metrics.csv").sort_values("batch_size")
    cats = [f"Batch {int(b)}" for b in df["batch_size"]]

    img, d = new_canvas(
        1260, 580,
        "Compiled ResNet-50 GPU Utilization & Memory Footprint",
        "GPU utilization reaches 100% saturation at batches 16-32 (provisional compute/SM-saturation-limited)",
    )
    draw_legend_row(d, 52, 102, [("GPU Util Avg (%)", EMERALD), ("Memory Controller Util (%)", PURPLE), ("Peak Allocated (MiB)", BLUE), ("Peak Reserved (MiB)", SLATE)], gap=22)

    draw_grouped_bars(
        d, (82, 165, 605, 505), cats,
        [
            ("GPU Util", [float(v) for v in df["gpu_util_avg_pct"]], EMERALD),
            ("Mem Util", [float(v) for v in df["memory_util_avg_pct"]], PURPLE),
        ],
        "Utilization (%)", y_max=115, fmt="{:.0f}%",
    )
    draw_grouped_bars(
        d, (695, 165, 1210, 505), cats,
        [
            ("Allocated", [float(v) for v in df["peak_allocated_mib"]], BLUE),
            ("Reserved", [float(v) for v in df["peak_reserved_mib"]], SLATE),
        ],
        "Peak GPU Memory (MiB)", y_max=400, fmt="{:.0f}",
    )
    d.text((52 * SS, 545 * SS), "Source: results/gpu_bottleneck_batch_metrics.csv  |  nvidia-smi sampled over device; PyTorch allocator peaks reset after warmup.", fill=MUTED, font=F_NOTE)
    save_fig(img, "04_gpu_utilization_and_memory.png")


# ============================================================
# Figure 5: Top 10 Compiled Convolution Layers (Horizontal Bars)
# ============================================================
def fig5_top_convs():
    df = pd.read_csv("results/compiled_convolution_top10.csv").head(10).iloc[::-1]
    labels = []
    vals = []
    for _, row in df.iterrows():
        layers = str(row["resnet_layer_names"]).split(";")
        short = layers[0] if len(layers) == 1 else f"{layers[0]}..{layers[-1]} ({len(layers)}x)"
        shape = str(row["weight_shape"]).replace(" ", "")
        labels.append(f"{short}  {shape}")
        vals.append(float(row["operator_cuda_time_ms"]))

    img, d = new_canvas(
        1180, 620,
        "Top 10 Compiled ResNet-50 Convolution Groups by CUDA Time",
        "Profiled over 10 iterations (batch 16, FP16 channels-last) — convolutions account for ~82.6% of total CUDA self time",
    )
    x0, y0, x1, y1 = 385 * SS, 130 * SS, 1105 * SS, 545 * SS
    ymax = nice_max(max(vals) * 1.15)

    d.rectangle([x0, y0, x1, y1], fill=CARD)
    for i in range(6):
        tv = ymax * i / 5
        px = x0 + (tv / ymax) * (x1 - x0)
        d.line([(px, y0), (px, y1)], fill=GRID, width=1 * SS)
        draw_centered_text(d, px, y1 + 18 * SS, f"{tv:.1f}", F_TICK, MUTED)

    row_h = (y1 - y0) / len(vals)
    for i, (lbl, val) in enumerate(zip(labels, vals)):
        cy = y0 + (i + 0.5) * row_h
        bh = row_h * 0.62
        bw = (val / ymax) * (x1 - x0)
        color = BLUE if i >= len(vals) - 3 else TEAL
        d.rounded_rectangle([x0, cy - bh / 2, x0 + bw, cy + bh / 2], radius=4 * SS, fill=color)
        draw_right_text(d, x0 - 12 * SS, cy, lbl, F_TICK, TEXT)
        d.text((x0 + bw + 8 * SS, cy - 7 * SS), f"{val:.2f} ms", fill=TEXT, font=F_VAL)

    d.line([(x0, y0), (x0, y1)], fill=AXIS_LINE, width=2 * SS)
    d.line([(x0, y1), (x1, y1)], fill=AXIS_LINE, width=2 * SS)
    draw_centered_text(d, (x0 + x1) / 2, y1 + 42 * SS, "Total Operator CUDA Time (ms across 10 profiled iterations)", F_AXIS, TEXT)
    save_fig(img, "05_top_convolutions_breakdown.png")


# ============================================================
# Figure 6: Custom Fused Triton InfoNCE — Speed & Memory Win!
# ============================================================
def fig6_infonce():
    df = pd.read_csv("results/contrastive_infonce_benchmark.csv")
    ns = sorted(df["N"].unique())
    x_idx = list(range(len(ns)))
    x_labels = [str(int(n)) for n in ns]

    methods = [
        ("pytorch_eager", "PyTorch Eager (O(N^2) mem)", RED),
        ("pytorch_compile", "PyTorch torch.compile", AMBER),
        ("triton_fused", "Custom Triton Fused Online-Softmax (O(N) mem)", EMERALD),
    ]
    lat_series, mem_series = [], []
    for key, label, col in methods:
        sub = df[df["method"] == key].set_index("N")
        lat_series.append((label, [float(sub.loc[n, "median_ms"]) for n in ns], col))
        mem_series.append((label, [float(sub.loc[n, "peak_extra_mib"]) for n in ns], col))

    img, d = new_canvas(
        1320, 620,
        "Custom Fused Triton InfoNCE Kernel: Latency & Peak VRAM vs. PyTorch",
        "Symmetric CLIP-style InfoNCE, forward + backward, D=128, FP16  |  At N=8,192: 3.01x faster & 249x less VRAM than eager",
    )
    draw_legend_row(d, 52, 102, [(lbl, col) for lbl, _, col in methods], gap=24)

    draw_line_chart(
        d, (82, 165, 625, 510),
        x_idx, lat_series,
        "Batch Size N", "Median Fwd+Bwd Latency (ms)",
        x_tick_labels=x_labels, y_min=0, y_max=36,
    )
    draw_line_chart(
        d, (725, 165, 1270, 510),
        x_idx, mem_series,
        "Batch Size N", "Peak Extra VRAM (MiB, log scale)",
        x_tick_labels=x_labels, log_y=True,
    )
    # Callout badges at N=8192
    d.rounded_rectangle([395 * SS, 180 * SS, 610 * SS, 224 * SS], radius=6 * SS, fill=(236, 253, 245), outline=EMERALD, width=2 * SS)
    draw_centered_text(d, 502 * SS, 202 * SS, "N=8192: 1.49x faster vs compile", F_VAL, EMERALD)

    d.rounded_rectangle([995 * SS, 180 * SS, 1255 * SS, 224 * SS], radius=6 * SS, fill=(236, 253, 245), outline=EMERALD, width=2 * SS)
    draw_centered_text(d, 1125 * SS, 202 * SS, "N=8192: 4.09 MiB vs 1,020 MiB", F_VAL, EMERALD)

    d.text((52 * SS, 578 * SS), "Triton online-softmax never materializes the N x N logits matrix in HBM — memory scales strictly linearly (0.13 -> 4.09 MiB).", fill=MUTED, font=F_NOTE)
    save_fig(img, "06_infonce_triton_speed_and_memory.png")


# ============================================================
# Figure 7: Contrastive Training Comparison (Val/Test Accuracy)
# ============================================================
def fig7_contrastive_training():
    t_sum = json.loads(Path("results/triton_infonce_training_summary.json").read_text())
    s_sum = json.loads(Path("results/supcon_training_summary.json").read_text())

    ep_labels = [f"{h['stage'][0]}{h['epoch']}" for h in t_sum["history"]]
    x_idx = list(range(len(ep_labels)))
    t_val = [h["val_acc"] * 100 for h in t_sum["history"]]
    s_val = [h["val_acc"] * 100 for h in s_sum["history"]]

    img, d = new_canvas(
        1300, 635,
        "Contrastive Fine-Tuning Results: ResNet-50 Validation & Test Accuracy",
        "H1-H2: head warmup (frozen backbone)  |  F1-F6: joint layer4 + classifier + projector fine-tuning",
    )
    draw_legend_row(d, 52, 102, [("Hybrid CE + Fused Triton InfoNCE", EMERALD), ("Hybrid CE + SupCon", BLUE), ("CE-Only Baseline", SLATE)], gap=26)

    draw_line_chart(
        d, (82, 165, 695, 510),
        x_idx,
        [
            ("Triton InfoNCE", t_val, EMERALD),
            ("SupCon", s_val, BLUE),
        ],
        "Training Epoch (Head / Fine-Tune)", "Validation Accuracy (%)",
        x_tick_labels=ep_labels, y_min=88, y_max=95,
        h_ref=(93.52, "CE Baseline Val (93.52%)", SLATE),
        h_ref_pos="left_above",
    )

    # Right: Final Test Accuracy Bar Comparison (zoomed 91-94.5% so gain is visible)
    rx0, ry0, rx1, ry1 = 775 * SS, 165 * SS, 1250 * SS, 510 * SS
    rmin, rmax = 91.5, 94.5
    d.rectangle([rx0, ry0, rx1, ry1], fill=CARD)
    for i in range(7):
        tv = rmin + (rmax - rmin) * i / 6
        py = ry1 - ((tv - rmin) / (rmax - rmin)) * (ry1 - ry0)
        d.line([(rx0, py), (rx1, py)], fill=GRID, width=1 * SS)
        draw_right_text(d, rx0 - 10 * SS, py, f"{tv:.1f}", F_TICK, MUTED)
    d.line([(rx0, ry0), (rx0, ry1)], fill=AXIS_LINE, width=2 * SS)
    d.line([(rx0, ry1), (rx1, ry1)], fill=AXIS_LINE, width=2 * SS)
    bar_items = [
        ("CE-Only\nBaseline", 92.93, SLATE),
        ("CE +\nSupCon", s_sum["test_acc"] * 100, BLUE),
        ("CE + Triton\nInfoNCE", t_sum["test_acc"] * 100, EMERALD),
    ]
    gw = (rx1 - rx0) / len(bar_items)
    for i, (blbl, bval, bcol) in enumerate(bar_items):
        bx0 = rx0 + (i + 0.22) * gw
        bx1 = rx0 + (i + 0.78) * gw
        by0 = ry1 - ((bval - rmin) / (rmax - rmin)) * (ry1 - ry0)
        d.rounded_rectangle([bx0, by0, bx1, ry1], radius=4 * SS, fill=bcol)
        draw_centered_text(d, (bx0 + bx1) / 2, by0 - 12 * SS, f"{bval:.2f}%", F_VAL, TEXT)
        draw_centered_text(d, (bx0 + bx1) / 2, ry1 + 22 * SS, blbl, F_TICK, TEXT)
    d.text((rx0, ry0 - 26 * SS), "Final Test Accuracy (%, zoomed 91.5-94.5%)", fill=TEXT, font=F_AXIS)

    d.text((52 * SS, 592 * SS), "Hybrid CE + Fused Triton InfoNCE improves test accuracy from 92.93% -> 93.67% (+0.74 pp, ~10.5% relative error reduction).", fill=MUTED, font=F_NOTE)
    save_fig(img, "07_contrastive_training_results.png")


# ============================================================
# Figure 8: Multimodal ResNet50-CLIP Zero-Shot & Unlabeled Dist
# ============================================================
def fig8_clip_multimodal():
    clip_sum = json.loads(Path("results/clip_training_summary.json").read_text())
    ret = json.loads(Path("results/clip_retrieval_results.json").read_text())

    hist = clip_sum["history"]
    x_idx = [h["epoch"] - 1 for h in hist]
    x_labels = [f"Ep {h['epoch']}" for h in hist]
    seen = [h["val_seen_prompt_acc"] * 100 for h in hist]
    unseen = [h["val_unseen_prompt_acc"] * 100 for h in hist]

    dist = ret["unlabeled_class_distribution"]
    classes = list(dist.keys())
    counts = [int(dist[c]) for c in classes]

    img, d = new_canvas(
        1300, 635,
        "Multimodal ResNet50-CLIP: Zero-Shot Accuracy & Unlabeled Corpus Indexing",
        "Fine-tuned ResNet-50 + 2-layer Transformer text encoder aligned with fused Triton InfoNCE (zero external NLP deps)",
    )
    draw_legend_row(d, 52, 102, [("Val Seen-Prompt Acc", BLUE), ("Val Strictly Unseen-Prompt Acc", EMERALD), ("seg_pred/ Count (7,301 total)", PURPLE)], gap=24)

    draw_line_chart(
        d, (82, 165, 625, 510),
        x_idx,
        [
            ("Seen Prompts", seen, BLUE),
            ("Unseen Prompts", unseen, EMERALD),
        ],
        "CLIP Alignment Epoch", "Zero-Shot Val Accuracy (%)",
        x_tick_labels=x_labels, y_min=80, y_max=96,
        h_ref=(clip_sum["test_unseen_prompt_acc"] * 100, f"Test Unseen ({clip_sum['test_unseen_prompt_acc']*100:.2f}%)", TEAL),
        h_ref_pos="left_below",
    )

    draw_grouped_bars(
        d, (715, 165, 1255, 510),
        classes,
        [("Count", counts, PURPLE)],
        "Predicted Count in seg_pred/", y_max=1600, fmt="{:.0f}",
    )
    d.text((52 * SS, 592 * SS), f"Indexed {ret['num_indexed_images']:,} unlabeled images in {ret['encode_sec']:.2f}s ({ret['encode_img_per_sec']:.1f} img/s)  |  6 text queries retrieved in {ret['batch_query_ms']:.1f} ms.", fill=MUTED, font=F_NOTE)
    save_fig(img, "08_clip_multimodal_results.png")


def main():
    fig1_throughput()
    fig2_latency_speedup()
    fig3_batch_scaling()
    fig4_gpu_bottleneck()
    fig5_top_convs()
    fig6_infonce()
    fig7_contrastive_training()
    fig8_clip_multimodal()
    print(f"\nAll 8 figures generated in {OUT_DIR}/")


if __name__ == "__main__":
    main()
