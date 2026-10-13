"""
DIV2K DataLoader
Loads the processed train/validation/test datasets.

Expected structure:

data/
├── train/
│   ├── original/
│   └── augmented/
├── validation/
│   └── original/
└── test/
    └── original/
"""

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader

from .steganography_dataset import SteganographyDataset


# ============================================================
# IMAGE DATASET
# ============================================================

# ============================================================
# CREATE DATALOADERS
# ============================================================

def create_dataloaders(config):

    print()
    print("=" * 60)
    print("DATASET LOADING")
    print("=" * 60)

    project_root = Path(config.get("project_root", Path(__file__).resolve().parents[1]))
    data_config = config.get("data", {})
    loader_config = data_config.get("loader", {})
    secret_config = config.get("secret", {})
    data_root = project_root / data_config.get("root", "data")
    image_size = int(data_config.get("image_size", 256))
    batch_size = int(loader_config.get("batch_size", 4)) #if batchsize is not specified, default to 4
    num_workers = int(loader_config.get("num_workers", 0)) #if num_workers is not specified, default to 0 (no parallel loading)
    train_dir = data_root / "train"
    validation_dir = data_root / "validation"
    test_dir = data_root / "test"
    secret_root = project_root / secret_config.get("root", "data/secret")
    train_secret_dir = secret_root / "train"
    validation_secret_dir = secret_root / "validation"
    test_secret_dir = secret_root / "test"

    for directory in (train_dir, validation_dir, test_dir,
                      train_secret_dir, validation_secret_dir):
        if not directory.exists():
            raise FileNotFoundError(f"Required dataset directory not found: {directory}")
    if not test_secret_dir.exists():
        test_secret_dir = validation_secret_dir

    print(f"Train directory      : {train_dir}")
    print(f"Validation directory : {validation_dir}")
    print(f"Test directory       : {test_dir}")

    # --------------------------------------------------------
    # Create datasets
    # --------------------------------------------------------

    train_dataset = SteganographyDataset(train_dir, train_secret_dir,
                                         image_size=image_size, training=True)

    validation_dataset = SteganographyDataset(validation_dir, validation_secret_dir,
                                              image_size=image_size, training=False)

    test_dataset = SteganographyDataset(test_dir, test_secret_dir,
                                        image_size=image_size, training=False)

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=bool(loader_config.get("shuffle_train", True)),
        num_workers=num_workers,
        # controls how many parallel data-loading subprocesses PyTorch uses,
        # and it mainly affects speed, not model behavior.
        pin_memory=torch.cuda.is_available()
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    # --------------------------------------------------------
    # Information
    # --------------------------------------------------------

    print()
    print("Dataset sizes:")
    print(
        f"Train      : {len(train_dataset)}"
    )
    print(
        f"Validation : {len(validation_dataset)}"
    )
    print(
        f"Test       : {len(test_dataset)}"
    )

    print()
    print("DataLoader configuration:")
    print(
        f"Batch size : {batch_size}"
    )
    print(
        f"Image size : {image_size} x {image_size}"
    )
    print(
        f"Workers    : {num_workers}"
    )

    # --------------------------------------------------------
    # Verify tensor
    # --------------------------------------------------------

    sample_batch = next(
        iter(train_loader)
    )

    print()
    print(
        "Sample tensor shape:",
        sample_batch["cover"].shape,
        sample_batch["secret"].shape
    )

    print("=" * 60)

    return (
        train_loader,
        validation_loader,
        test_loader
    )