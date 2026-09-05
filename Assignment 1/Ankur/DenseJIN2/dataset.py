"""
dataset.py
===========
Loads every image from DIV2K_train_HR and DIV2K_valid_HR into RAM
(as uint8 numpy arrays, i.e. still JPEG/PNG-decoded but NOT resized to
float, which keeps memory usage as low as reasonably possible), pools
them together, and carves out `test_split_ratio` (default 20%) as the
held-out test set. The remaining 80% is the training set.

Random 128x128 patches are cropped on the fly for training; a
deterministic CENTER crop is used for validation / test, matching the
paper: "we employ a central cropping strategy during the testing phase."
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
    return sorted(paths)


def _load_image(path: str, max_side: int = None) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if max_side is not None:
        w, h = img.size
        scale = max_side / max(w, h)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)), Image.BICUBIC)
    return np.array(img, dtype=np.uint8)  # (H, W, 3)


def build_image_pool(data_root: str, train_dir_name: str, valid_dir_name: str,
                      max_side: int = None, verbose: bool = True):
    """Loads every image from both DIV2K folders into RAM and returns a
    single flat list of numpy uint8 arrays."""
    train_folder = os.path.join(data_root, train_dir_name)
    valid_folder = os.path.join(data_root, valid_dir_name)

    paths = []
    for folder in (train_folder, valid_folder):
        if os.path.isdir(folder):
            paths.extend(_list_images(folder))
        else:
            print(f"[dataset] WARNING: folder not found: {folder}")

    if len(paths) == 0:
        raise FileNotFoundError(
            f"No images found under {train_folder} or {valid_folder}. "
            f"Make sure DIV2K_train_HR / DIV2K_valid_HR exist under "
            f"{data_root}."
        )

    images = []
    for i, p in enumerate(paths):
        images.append(_load_image(p, max_side=max_side))
        if verbose and (i + 1) % 100 == 0:
            print(f"[dataset] loaded {i + 1}/{len(paths)} images into RAM")

    if verbose:
        total_bytes = sum(im.nbytes for im in images)
        print(f"[dataset] loaded {len(images)} images "
              f"({total_bytes / 1e9:.2f} GB in RAM)")

    return images


def split_pool(images, test_split_ratio: float = 0.2, seed: int = 42):
    idx = list(range(len(images)))
    random.Random(seed).shuffle(idx)

    n_test = max(1, int(len(idx) * test_split_ratio))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]

    train_images = [images[i] for i in train_idx]
    test_images = [images[i] for i in test_idx]
    return train_images, test_images


class DenseJINDataset(Dataset):
    """Yields single images as float tensors in [0,1], CHW. Cover/secret
    pairing is done by the training loop (two independent batches drawn
    from the same pool, see train.py)."""

    def __init__(self, images, patch_size: int = 128, train: bool = True):
        self.images = images
        self.patch_size = patch_size
        self.train = train

    def __len__(self):
        return len(self.images)

    def _crop(self, img: np.ndarray) -> np.ndarray:
        h, w, _ = img.shape
        ps = self.patch_size

        # Pad if the image is smaller than the patch size.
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
        tensor = torch.from_numpy(patch.copy()).permute(2, 0, 1).float() / 255.0
        return tensor
