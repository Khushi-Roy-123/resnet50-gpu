
import torch
from src.models.resnet import get_model
from src.data import get_loaders

device = "cuda" if torch.cuda.is_available() else "cpu"

_, _, test_loader = get_loaders("data", 16)

checkpoint = torch.load(
    "results/best_model.pth",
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
