
from src.data import get_loaders

train, val, test = get_loaders()

print("Training images:", len(train.dataset))
print("Validation images:", len(val.dataset))
print("Testing images:", len(test.dataset))

x, y = next(iter(train))

print("Image shape:", x.shape)
print("Labels shape:", y.shape)
