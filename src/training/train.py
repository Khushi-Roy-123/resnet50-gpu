from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.amp import autocast, GradScaler

from src.models.resnet import get_model
from src.data import get_loaders


BATCH_SIZE = 16
EPOCHS_HEAD = 3
EPOCHS_FINE = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_PATH = Path("results/best_model.pth")
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)


train_loader, val_loader, test_loader = get_loaders(
    path="data",
    batch_size=BATCH_SIZE
)

classes = train_loader.dataset.dataset.classes
print("Classes:", classes)


model = get_model(num_classes=len(classes))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
scaler = GradScaler("cuda", enabled=DEVICE == "cuda")

def run_epoch(loader, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=DEVICE == "cuda"
            ):
                output = model(x)
                loss = criterion(output, y)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * y.size(0)
        correct += (output.argmax(1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


best_acc = 0

def train_stage(epochs, lr, stage):
    global best_acc

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=lr, weight_decay=1e-4)

    for epoch in range(epochs):
        train_loss, train_acc = run_epoch(
            train_loader, optimizer
        )

        val_loss, val_acc = run_epoch(val_loader)

        print(
            f"{stage} | Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc

            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "val_accuracy": best_acc
            }, CHECKPOINT_PATH)


for p in model.parameters():
    p.requires_grad = False

for p in model.fc.parameters():
    p.requires_grad = True

train_stage(EPOCHS_HEAD, 1e-3, "HEAD")


for p in model.layer4.parameters():
    p.requires_grad = True

train_stage(EPOCHS_FINE, 1e-4, "FINE-TUNE")

print("Best validation accuracy:", best_acc)
print("Model saved!")

# Two-stage FP16 AMP transfer-learning script that trains the head first, then fine-tunes layer4, saving the best checkpoint.
