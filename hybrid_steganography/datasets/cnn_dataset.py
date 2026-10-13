from pathlib import Path
import random
from typing import List, Tuple

from PIL import Image
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def get_image_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _source_id(path: Path, augmented_prefixes: Tuple[str, ...]) -> str:
    stem = path.stem.casefold()
    for prefix in augmented_prefixes:
        if stem.startswith(prefix.casefold()):
            stem = stem[len(prefix):]
            break
    return stem


class PairedImageDataset(Dataset):
    """Pair split-local files by sorted index modulo and prepare RGB tensors."""

    def __init__(
        self,
        image_dir: Path,
        secret_exclude_prefixes: Tuple[str, ...] = ("aug",),
        secret_pool_offset: int = 1,
        image_size: int = 128,
    ):
        self.image_dir = Path(image_dir)
        self.cover_files = get_image_files(self.image_dir)
        self.secret_exclude_prefixes = tuple(secret_exclude_prefixes)
        self.image_size = int(image_size)
        self.secret_pool_offset = int(secret_pool_offset)
        if self.image_size < 1:
            raise ValueError("image_size must be positive.")
        self.secret_files = [
            path
            for path in self.cover_files
            if not any(
                path.stem.casefold().startswith(prefix.casefold())
                for prefix in self.secret_exclude_prefixes
            )
        ]

        if not self.cover_files:
            raise RuntimeError(f"No cover images found in: {self.image_dir}")
        if not self.secret_files:
            raise RuntimeError(f"No non-augmented secret images found in: {self.image_dir}")

        self.source_ids = {
            _source_id(path, self.secret_exclude_prefixes)
            for path in self.cover_files
        }
        self.pairs = [
            (
                self.cover_files[index % len(self.cover_files)],
                self.secret_files[
                    (index + self.secret_pool_offset) % len(self.secret_files)
                ],
            )
            for index in range(max(len(self.cover_files), len(self.secret_files)))
        ]
        self._validate_no_self_pairs()
        self.image_sizes = self._validate_pair_dimensions()

    def _validate_no_self_pairs(self) -> None:
        for index, (cover_path, secret_path) in enumerate(self.pairs):
            cover_id = _source_id(cover_path, self.secret_exclude_prefixes)
            secret_id = _source_id(secret_path, self.secret_exclude_prefixes)
            if cover_id == secret_id:
                raise ValueError(
                    f"Secret pool offset {self.secret_pool_offset} creates a "
                    f"self-source pair at index {index}: {cover_path} and {secret_path}."
                )

    def _validate_pair_dimensions(self):
        cover_sizes = []
        for path in self.cover_files:
            try:
                with Image.open(path) as image:
                    image.verify()
                    original_size = image.size
            except Exception as error:
                raise RuntimeError(f"Could not verify image: {path}") from error
            cover_sizes.append(original_size)
        return [(self.image_size, self.image_size)] * len(cover_sizes)

    def __len__(self) -> int:
        return len(self.pairs)

    @staticmethod
    def _load_rgb(path: Path, image_size: int) -> torch.Tensor:
        try:
            with Image.open(path) as image:
                image.load()
                rgb = image.convert("RGB")
                resized = rgb.resize(
                    (image_size, image_size),
                    resample=Image.Resampling.BILINEAR,
                )
                array = np.asarray(resized, dtype=np.uint8).copy()
        except Exception as error:
            raise RuntimeError(f"Could not load image: {path}") from error
        tensor = torch.from_numpy(array).permute(2, 0, 1).to(torch.float32).div_(255.0)
        if tensor.ndim != 3 or tensor.shape[0] != 3:
            raise ValueError(f"Image did not convert to RGB tensor: {path}")
        if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
            raise ValueError(f"Image normalization failed for: {path}")
        return tensor

    def __getitem__(self, index: int):
        cover_path, secret_path = self.pairs[index]
        cover = self._load_rgb(cover_path, self.image_size)
        secret = self._load_rgb(secret_path, self.image_size)
        if cover.shape != secret.shape:
            raise ValueError(
                f"Paired images must have matching RGB tensor shapes: "
                f"{cover_path} has {tuple(cover.shape)}, "
                f"{secret_path} has {tuple(secret.shape)}."
            )
        return {
            "cover": cover,
            "secret": secret,
            "cover_path": str(cover_path),
            "secret_path": str(secret_path),
        }


class ShapeBatchSampler(Sampler):
    """Batch equal-sized samples deterministically, with optional train shuffling."""

    def __init__(
        self,
        dataset,
        batch_size: int,
        shuffle: bool,
        seed: int = 42,
        max_batches: int = None,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.max_batches = max_batches
        if not hasattr(dataset, "image_sizes"):
            raise TypeError("ShapeBatchSampler requires a dataset with image_sizes.")

        grouped_indices = {}
        for index, size in enumerate(dataset.image_sizes):
            grouped_indices.setdefault(size, []).append(index)
        self.groups = list(grouped_indices.values())

    def __iter__(self):
        generator = random.Random(self.seed + self.epoch)
        self.epoch += 1
        groups = [list(group) for group in self.groups]
        if self.shuffle:
            for group in groups:
                generator.shuffle(group)
            generator.shuffle(groups)
        yielded = 0
        for group in groups:
            for start in range(0, len(group), self.batch_size):
                yield group[start:start + self.batch_size]
                yielded += 1
                if self.max_batches is not None and yielded >= self.max_batches:
                    return

    def __len__(self):
        total = sum(
            (len(group) + self.batch_size - 1) // self.batch_size
            for group in self.groups
        )
        return min(total, self.max_batches) if self.max_batches is not None else total


def create_cnn_dataloaders(config):
    project_root = Path(config.get("project_root", Path(__file__).resolve().parents[1]))
    data_config = config.get("data", {})
    root = Path(data_config.get("root", "data_cnn"))
    if not root.is_absolute():
        root = project_root / root
    if not root.is_dir():
        raise FileNotFoundError(f"CNN dataset root does not exist: {root}")

    split_directories = data_config.get("splits", {})
    expected_splits = ("train", "validation", "test")
    if any(split not in split_directories for split in expected_splits):
        raise ValueError(
            "CNN data.splits must map train, validation, and test to the "
            "existing prepared split directories."
        )

    loader_config = data_config.get("loader", {})
    batch_size = int(loader_config.get("batch_size", 1))
    num_workers = int(loader_config.get("num_workers", 0))
    if batch_size < 1 or num_workers < 0:
        raise ValueError("DataLoader batch_size must be positive and num_workers non-negative.")

    augmented_prefixes = tuple(
        data_config.get("augmented_prefixes", ["aug"])
    )
    image_size = int(data_config.get("image_size", 128))
    secret_pool_offset = int(data_config.get("secret_pool_offset", 1))
    datasets = {}
    for split in expected_splits:
        split_dir = root / split_directories[split]
        datasets[split] = PairedImageDataset(
            split_dir,
            secret_exclude_prefixes=augmented_prefixes,
            secret_pool_offset=secret_pool_offset,
            image_size=image_size,
        )
    if any(len(datasets[split]) < 1 for split in expected_splits):
        raise ValueError("Each prepared split must contain at least one paired sample.")

    split_names = list(expected_splits)
    for index, split in enumerate(split_names):
        for other_split in split_names[index + 1:]:
            overlap = datasets[split].source_ids & datasets[other_split].source_ids
            if overlap:
                raise ValueError(
                    f"Source image IDs overlap between {split} and {other_split}: "
                    f"{sorted(overlap)[:5]}"
                )

    seed = int(config.get("project", {}).get("seed", 42))
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_sampler=ShapeBatchSampler(
                datasets["train"],
                batch_size,
                shuffle=bool(loader_config.get("shuffle_train", True)),
                seed=seed,
            ),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed + 1),
        ),
        "validation": DataLoader(
            datasets["validation"],
            batch_sampler=ShapeBatchSampler(datasets["validation"], batch_size, shuffle=False),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed + 2),
        ),
        "test": DataLoader(
            datasets["test"],
            batch_sampler=ShapeBatchSampler(datasets["test"], batch_size, shuffle=False),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed + 3),
        ),
    }

    for split in expected_splits:
        dataset = datasets[split]
        print(
            f"{split}: covers={len(dataset.cover_files)}, "
            f"secret_pool={len(dataset.secret_files)}, "
            f"paired_samples={len(dataset)} "
            f"image_size={dataset.image_size}, "
            f"secret_pool_offset={dataset.secret_pool_offset} "
            f"({dataset.image_dir})"
        )

    return loaders["train"], loaders["validation"], loaders["test"]
