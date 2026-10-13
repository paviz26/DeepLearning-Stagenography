from pathlib import Path

import torch
import yaml

from datasets.dataloader import create_dataloaders


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def main():
    print("=" * 60)
    print("Dataset Pipeline Test")
    print("=" * 60)

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    image_size = int(config["data"]["image_size"])

    train_loader, val_loader, test_loader = create_dataloaders(config)

    print()
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))

    print()
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    batch = next(iter(train_loader))
    cover = batch["cover"]
    secret = batch["secret"]

    print()
    print("Cover tensor:")
    print("  Shape:", cover.shape)
    print("  Type:", cover.dtype)
    print("  Min:", cover.min().item())
    print("  Max:", cover.max().item())

    print()
    print("Secret tensor:")
    print("  Shape:", secret.shape)
    print("  Type:", secret.dtype)
    print("  Min:", secret.min().item())
    print("  Max:", secret.max().item())

    assert cover.ndim == 4
    assert secret.ndim == 4

    assert cover.shape[1] == 3
    assert secret.shape[1] == 3

    assert cover.shape[2] == image_size
    assert cover.shape[3] == image_size

    assert secret.shape[2] == image_size
    assert secret.shape[3] == image_size

    print()
    print("Dataset pipeline test successful.")


if __name__ == "__main__":
    main()