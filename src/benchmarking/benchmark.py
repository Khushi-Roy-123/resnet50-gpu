
import torch
import numpy as np
from torch.amp import autocast
from src.models.resnet import get_model

DEVICE = "cuda"
BATCH_SIZES = [1, 8, 16, 32]
WARMUP = 30
ITERATIONS = 100

# Load trained model
checkpoint = torch.load(
    "results/best_model.pth",
    map_location=DEVICE,
    weights_only=False
)

model = get_model(len(checkpoint["classes"]))
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE).eval()

def benchmark(batch_size, use_fp16):

    x = torch.randn(
        batch_size, 3, 224, 224,
        device=DEVICE
    )

    def forward():
        if use_fp16:
            with autocast("cuda", dtype=torch.float16):
                return model(x)
        return model(x)

    with torch.inference_mode():

        # Warmup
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
            start.elapsed_time(end)
            for start, end in times
        ])

        avg = latency.mean()
        median = np.median(latency)
        p95 = np.percentile(latency, 95)
        throughput = batch_size * 1000 / avg

        memory = (
            torch.cuda.max_memory_allocated() / 1024**2
        )

    return avg, median, p95, throughput, memory


print("\nRESNET-50 INFERENCE BENCHMARK")
print("=" * 85)

results = []

for fp16 in [False, True]:

    mode = "FP16" if fp16 else "FP32"
    print(f"\nMode: {mode}")

    for bs in BATCH_SIZES:

        avg, med, p95, fps, mem = benchmark(bs, fp16)

        results.append(
            (mode, bs, avg, med, p95, fps, mem)
        )

        print(
            f"Batch: {bs:2d} | "
            f"Avg: {avg:.3f} ms | "
            f"Median: {med:.3f} ms | "
            f"P95: {p95:.3f} ms | "
            f"Throughput: {fps:.2f} img/s | "
            f"Memory: {mem:.2f} MB"
        )

# Save results
import pandas as pd

df = pd.DataFrame(
    results,
    columns=[
        "Mode", "Batch Size", "Avg Latency",
        "Median Latency", "P95 Latency",
        "Throughput", "Peak Memory"
    ]
)

df.to_csv("results/baseline.csv", index=False)

print("\nSaved: results/baseline.csv")
