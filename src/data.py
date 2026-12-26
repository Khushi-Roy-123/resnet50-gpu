from pathlib import Path

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

EXPECTED_CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")


def _require_dataset_directory(path):
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {path}. "
            "Provision the Intel scene dataset and verify the nested "
            "seg_train/seg_train and seg_test/seg_test folders described in "
            "DATASET_CHECKPOINT.md."
        )
    return path


def _validate_image_folder(path, split_name, transform):
    path = _require_dataset_directory(path)
    try:
        dataset = datasets.ImageFolder(str(path), transform=transform)
    except Exception as error:
        raise RuntimeError(
            f"Unable to open {split_name} ImageFolder at {path}: {error}"
        ) from error

    if tuple(dataset.classes) != EXPECTED_CLASSES:
        raise RuntimeError(
            f"Invalid {split_name} dataset classes in {path}: {dataset.classes}. "
            f"Expected exactly {list(EXPECTED_CLASSES)}."
        )
    return dataset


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

    train_path = Path(path) / "seg_train" / "seg_train"
    test_path = Path(path) / "seg_test" / "seg_test"

    train_data = _validate_image_folder(train_path, "training", train_tf)
    val_data = _validate_image_folder(train_path, "validation", test_tf)
    test_data = _validate_image_folder(test_path, "test", test_tf)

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

# Validates Intel scene ImageFolder directories and builds seeded train/validation/test PyTorch DataLoaders.
