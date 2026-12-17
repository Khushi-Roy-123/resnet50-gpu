
import torch
import numpy as np
from torch.amp import autocast
from src.models.resnet import get_model

DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP = 30
ITERATIONS = 100

checkpoint = torch.load(
    "results/best_model.pth",
    map_location=DEVICE,
    weights_only=False
)

def load_model(compile_model=False):

    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(DEVICE).eval()
    model = model.to(memory_format=torch.channels_last)

    if compile_model:
        model = torch.compile(model)

    return model

def benchmark(compile_model):

    model = load_model(compile_model)

    x = torch.randn(
        BATCH_SIZE, 3, 224, 224,
        device=DEVICE
    ).contiguous(memory_format=torch.channels_last)

    def forward():
        with torch.inference_mode():
            with autocast("cuda", dtype=torch.float16):
                return model(x)

    print("Compiling / warming up...")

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
        "avg": avg,
        "median": np.median(latency),
        "p95": np.percentile(latency, 95),
        "throughput": BATCH_SIZE * 1000 / avg,
        "memory": torch.cuda.max_memory_allocated() / 1024**2
    }

for compiled in [False, True]:

    print("\nCompiled:", compiled)

    result = benchmark(compiled)

    for key, value in result.items():
        print(f"{key}: {value:.3f}")
