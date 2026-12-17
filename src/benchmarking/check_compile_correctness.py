
import torch
from torchvision import models
from src.data import get_loaders

DEVICE = "cuda"
CHECKPOINT = "results/best_model.pth"
BATCH_SIZE = 16

# Load validation data
_, val_loader, _ = get_loaders(batch_size=BATCH_SIZE)

# Load model
checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 6)
model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(DEVICE).eval()
model = model.to(memory_format=torch.channels_last)

# Compile
compiled_model = torch.compile(model)

errors = []
eager_correct = 0
compiled_correct = 0
agreements = 0
total = 0

print("Running validation comparison...")

with torch.inference_mode():
    for images, labels in val_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        images = images.contiguous(
            memory_format=torch.channels_last
        )

        with torch.autocast("cuda", dtype=torch.float16):
            eager_out = model(images)
            compiled_out = compiled_model(images)

        eager_out = eager_out.float()
        compiled_out = compiled_out.float()

        diff = (eager_out - compiled_out).abs()
        errors.append(diff.flatten().cpu())

        eager_pred = eager_out.argmax(dim=1)
        compiled_pred = compiled_out.argmax(dim=1)

        eager_correct += (eager_pred == labels).sum().item()
        compiled_correct += (compiled_pred == labels).sum().item()

        agreements += (eager_pred == compiled_pred).sum().item()
        total += labels.size(0)

torch.cuda.synchronize()

errors = torch.cat(errors)

print("\n--- Validation Correctness ---")
print(f"Images tested: {total}")
print(f"Eager accuracy: {100 * eager_correct / total:.2f}%")
print(f"Compiled accuracy: {100 * compiled_correct / total:.2f}%")
print(f"Prediction agreement: {100 * agreements / total:.2f}%")

print("\n--- Numerical Differences ---")
print(f"Maximum error: {errors.max().item():.8f}")
print(f"Mean error: {errors.mean().item():.8f}")
print(f"99th percentile error: {torch.quantile(errors, 0.99).item():.8f}")

print("\nOutputs finite:", torch.isfinite(errors).all().item())

import torch
from torchvision import models
from src.data import get_loaders

DEVICE = "cuda"
CHECKPOINT = "results/best_model.pth"
BATCH_SIZE = 16

# Load validation data
_, val_loader, _ = get_loaders(batch_size=BATCH_SIZE)

# Load model
checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 6)
model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(DEVICE).eval()
model = model.to(memory_format=torch.channels_last)

# Compile
compiled_model = torch.compile(model)

errors = []
eager_correct = 0
compiled_correct = 0
agreements = 0
total = 0

print("Running validation comparison...")

with torch.inference_mode():
    for images, labels in val_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        images = images.contiguous(
            memory_format=torch.channels_last
        )

        with torch.autocast("cuda", dtype=torch.float16):
            eager_out = model(images)
            compiled_out = compiled_model(images)

        eager_out = eager_out.float()
        compiled_out = compiled_out.float()

        diff = (eager_out - compiled_out).abs()
        errors.append(diff.flatten().cpu())

        eager_pred = eager_out.argmax(dim=1)
        compiled_pred = compiled_out.argmax(dim=1)

        eager_correct += (eager_pred == labels).sum().item()
        compiled_correct += (compiled_pred == labels).sum().item()

        agreements += (eager_pred == compiled_pred).sum().item()
        total += labels.size(0)

torch.cuda.synchronize()

errors = torch.cat(errors)

print("\n--- Validation Correctness ---")
print(f"Images tested: {total}")
print(f"Eager accuracy: {100 * eager_correct / total:.2f}%")
print(f"Compiled accuracy: {100 * compiled_correct / total:.2f}%")
print(f"Prediction agreement: {100 * agreements / total:.2f}%")

print("\n--- Numerical Differences ---")
print(f"Maximum error: {errors.max().item():.8f}")
print(f"Mean error: {errors.mean().item():.8f}")
print(f"99th percentile error: {torch.quantile(errors, 0.99).item():.8f}")

print("\nOutputs finite:", torch.isfinite(errors).all().item())
