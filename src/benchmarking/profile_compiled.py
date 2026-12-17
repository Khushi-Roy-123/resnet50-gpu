
import torch
from torchvision import models
from torch.profiler import profile, ProfilerActivity
from src.data import get_loaders

_, val_loader, _ = get_loaders(batch_size=16)

checkpoint = torch.load(
    "results/best_model.pth",
    map_location="cpu",
    weights_only=False
)

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 6)
model.load_state_dict(checkpoint["model_state_dict"])

model = model.cuda().eval()
model = model.to(memory_format=torch.channels_last)
model = torch.compile(model)

images, _ = next(iter(val_loader))
images = images.cuda().contiguous(
    memory_format=torch.channels_last
)

# Warmup and compilation
with torch.inference_mode():
    for _ in range(30):
        with torch.autocast("cuda", dtype=torch.float16):
            model(images)

torch.cuda.synchronize()

# Profile
with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA
    ],
    record_shapes=True
) as prof:

    with torch.inference_mode():
        for _ in range(20):
            with torch.autocast("cuda", dtype=torch.float16):
                model(images)

torch.cuda.synchronize()

print(prof.key_averages().table(
    sort_by="self_cuda_time_total",
    row_limit=20
))

prof.export_chrome_trace("results/profile_compiled.json")
