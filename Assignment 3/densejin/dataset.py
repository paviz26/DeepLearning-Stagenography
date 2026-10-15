"""
dataset.py
===========
Loads images independently of the configured train, validation, and test
folders. Images are kept as uint8 NumPy arrays in RAM and converted to float
tensors only when sampled.

Training uses random patches; validation and test use deterministic center
crops.
"""

import os
import glob
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def _list_images(folder: str):
    paths = []
    for ext in IMG_EXTS:
        paths.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        paths.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return sorted(set(paths))


def _load_image(path: str, max_side: int = None) -> np.ndarray:
    with Image.open(path) as source:
        img = source.convert("RGB")
    if max_side is not None:
        w, h = img.size
        scale = max_side / max(w, h)
        if scale < 1.0:
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
    return np.array(img, dtype=np.uint8)  # (H, W, 3)


def _resolve_folder(data_root: str, folder_name: str) -> str:
    """Absolute config paths are used as-is; relative paths are under data_root."""
    return folder_name if os.path.isabs(folder_name) else os.path.join(data_root, folder_name)


def load_images_from_folder(data_root: str, folder_name: str,
                            max_side: int = None, split_name: str = "dataset",
                            verbose: bool = True):
    """Load every image from one configured split folder into RAM."""
    folder = _resolve_folder(data_root, folder_name)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"[{split_name}] folder not found: {folder}")

    paths = _list_images(folder)
    if not paths:
        raise FileNotFoundError(f"[{split_name}] no supported images found in: {folder}")

    images = []
    for i, path in enumerate(paths, start=1):
        images.append(_load_image(path, max_side=max_side))
        if verbose and i % 100 == 0:
            print(f"[dataset:{split_name}] loaded {i}/{len(paths)} images into RAM")

    if verbose:
        total_bytes = sum(im.nbytes for im in images)
        print(f"[dataset:{split_name}] loaded {len(images)} images from {folder} "
              f"({total_bytes / 1e9:.2f} GB in RAM)")
    return images


# Kept for compatibility with older scripts; the updated train.py does not
# combine folders or create a synthetic test split.
def build_image_pool(data_root: str, train_dir_name: str, valid_dir_name: str,
                     max_side: int = None, verbose: bool = True):
    images = []
    for name, folder_name in (("train", train_dir_name), ("validation", valid_dir_name)):
        images.extend(load_images_from_folder(data_root, folder_name, max_side,
                                              split_name=name, verbose=verbose))
    return images


def split_pool(images, test_split_ratio: float = 0.2, seed: int = 42):
    """Legacy helper retained for compatibility; not used by updated training."""
    idx = list(range(len(images)))
    random.Random(seed).shuffle(idx)
    n_test = max(1, int(len(idx) * test_split_ratio))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return [images[i] for i in train_idx], [images[i] for i in test_idx]


class DenseJINDataset(Dataset):
    """Yields single images as float tensors in [0,1], CHW."""

    def __init__(self, images, patch_size: int = 128, train: bool = True):
        self.images = images
        self.patch_size = patch_size
        self.train = train

    def __len__(self):
        return len(self.images)

    def _crop(self, img: np.ndarray) -> np.ndarray:
        h, w, _ = img.shape
        ps = self.patch_size
        if h < ps or w < ps:
            pad_h = max(0, ps - h)
            pad_w = max(0, ps - w)
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            h, w, _ = img.shape

        if self.train:
            top = random.randint(0, h - ps)
            left = random.randint(0, w - ps)
        else:
            top = (h - ps) // 2
            left = (w - ps) // 2
        return img[top:top + ps, left:left + ps, :]

    def __getitem__(self, idx):
        img = self.images[idx]
        patch = self._crop(img)
        return torch.from_numpy(patch.copy()).permute(2, 0, 1).float() / 255.0