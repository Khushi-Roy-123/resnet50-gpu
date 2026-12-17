
import torch
from torch.profiler import (
    profile,
    ProfilerActivity,
    record_function
)

from src.models.resnet import get_model

DEVICE = "cuda"
BATCH_SIZE = 16

checkpoint = torch.load(
    "results/best_model.pth",
    map_location=DEVICE,
    weights_only=False
)

model = get_model(len(checkpoint["classes"]))
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE).eval()

x = torch.randn(
    BATCH_SIZE, 3, 224, 224,
    device=DEVICE
)

# Warmup
with torch.inference_mode():
    for _ in range(20):
        with torch.autocast("cuda", dtype=torch.float16):
            model(x)

torch.cuda.synchronize()

# Profile
with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA
    ],
    record_shapes=True,
    profile_memory=True
) as prof:

    with torch.inference_mode():
        for _ in range(10):
            with record_function("ResNet50_Inference"):
                with torch.autocast(
                    "cuda",
                    dtype=torch.float16
                ):
                    model(x)

            prof.step()

torch.cuda.synchronize()

print("\nGPU OPERATION PROFILE\n")

print(
    prof.key_averages().table(
        sort_by="self_cuda_time_total",
        row_limit=25
    )
)

prof.export_chrome_trace("results/profile.json")

print("\nTrace saved to results/profile.json")
