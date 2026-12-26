from src.data import get_loaders


def main():
    train, val, test = get_loaders()

    print("Training images:", len(train.dataset))
    print("Validation images:", len(val.dataset))
    print("Testing images:", len(test.dataset))

    x, y = next(iter(train))

    print("Image shape:", x.shape)
    print("Labels shape:", y.shape)


if __name__ == "__main__":
    main()

# Prints dataset split sizes (train/val/test) and a sample batch shape to verify the data pipeline.
