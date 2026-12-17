
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

def get_loaders(path="data", batch_size=16):

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    train_path = f"{path}/seg_train/seg_train"
    test_path = f"{path}/seg_test/seg_test"

    train_data = datasets.ImageFolder(train_path, train_tf)
    val_data = datasets.ImageFolder(train_path, test_tf)
    test_data = datasets.ImageFolder(test_path, test_tf)

    g = torch.Generator().manual_seed(42)
    ids = torch.randperm(len(train_data), generator=g).tolist()

    cut = int(0.8 * len(ids))

    train_set = Subset(train_data, ids[:cut])
    val_set = Subset(val_data, ids[cut:])

    train_loader = DataLoader(
        train_set, batch_size=batch_size,
        shuffle=True, num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_set, batch_size=batch_size,
        shuffle=False, num_workers=4,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_data, batch_size=batch_size,
        shuffle=False, num_workers=4,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
