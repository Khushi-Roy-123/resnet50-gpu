
import torch
import numpy as np
import pandas as pd

from torch.amp import autocast
from src.models.resnet import get_model

DEVICE = "cuda"
BATCH_SIZES = [1, 8, 16, 32]
WARMUP = 30
ITERATIONS = 100

checkpoint = torch.load(
    "results/best_model.pth",
    map_location=DEVICE,
    weights_only=False
)

def benchmark(batch_size, channels_last):

    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE).eval()

    x = torch.randn(
        batch_size, 3, 224, 224,
        device=DEVICE
    )

    if channels_last:
        model = model.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)

    with torch.inference_mode():

        def forward():
            with autocast("cuda", dtype=torch.float16):
                return model(x)

        for _ in range(WARMUP):
            forward()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        times = []

        for _ in range(ITERATIONS):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            forward()
            end.record()

            times.append((start, end))

        torch.cuda.synchronize()

        latency = np.array([
            s.elapsed_time(e) for s, e in times
        ])

        avg = latency.mean()

        return {
            "Latency": avg,
            "Median": np.median(latency),
            "P95": np.percentile(latency, 95),
            "Throughput": batch_size * 1000 / avg,
            "Memory": torch.cuda.max_memory_allocated() / 1024**2
        }


results = []

for layout in [False, True]:

    name = "Channels Last" if layout else "NCHW"
    print(f"\n{name}")

    for bs in BATCH_SIZES:

        r = benchmark(bs, layout)

        print(
            f"Batch {bs:2d} | "
            f"Latency: {r['Latency']:.3f} ms | "
            f"Throughput: {r['Throughput']:.2f} img/s | "
            f"P95: {r['P95']:.3f} ms | "
            f"Memory: {r['Memory']:.2f} MB"
        )

        results.append({
            "Layout": name,
            "Batch": bs,
            **r
        })

pd.DataFrame(results).to_csv(
    "results/layout_comparison.csv",
    index=False
)

print("\nSaved layout_comparison.csv")
