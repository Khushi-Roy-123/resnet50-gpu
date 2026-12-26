from pathlib import Path

import torch
from src.models.resnet import get_model
from src.data import get_loaders

device = "cuda" if torch.cuda.is_available() else "cpu"

_, _, test_loader = get_loaders("data", 16)

checkpoint_path = Path("results/best_model.pth")
if not checkpoint_path.is_file():
    raise FileNotFoundError(
        f"Checkpoint not found: {checkpoint_path}. Train with "
        "`python -m src.training.train` or provision the documented checkpoint "
        "before running evaluation."
    )

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False
)

model = get_model(len(checkpoint["classes"]))
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=device == "cuda"
        ):
            output = model(x)

        correct += (output.argmax(1) == y).sum().item()
        total += y.size(0)

print("Test Accuracy:", correct / total * 100, "%")

# Loads results/best_model.pth and computes FP16 AMP classification accuracy on the test split.
