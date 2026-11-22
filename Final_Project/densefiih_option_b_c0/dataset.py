"""
dataset.py
==========
Loads images from one folder per split (there are no separate cover/secret
folders). Images are kept as uint8 NumPy arrays in RAM and converted to float
tensors only when sampled.

Training uses random patches; validation and test use deterministic center
crops. As in PRIS, a batch of images is split into two equal halves: the
first half is used as cover and the second half as secret.
"""

import glob
import os
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
_RESAMPLE_BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


def _list_images(folder: str, extensions=IMG_EXTS):
    paths = []
    for ext in extensions:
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
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                             _RESAMPLE_BICUBIC)
    return np.array(img, dtype=np.uint8)  # (H, W, 3)


def _resolve_folder(data_root: str, folder_name: str) -> str:
    """Absolute config paths are used as-is; relative paths are under data_root."""
    return folder_name if os.path.isabs(folder_name) else os.path.join(data_root, folder_name)


def resolve_patch_size(data_cfg: dict) -> int:
    """Read the patch size from config; `image_size` is accepted as an alias."""
    value = data_cfg.get("patch_size", data_cfg.get("image_size", 256))
    return int(value)


def load_images_from_folder(data_root: str, folder_name: str,
                            max_side: int = None, split_name: str = "dataset",
                            extensions=IMG_EXTS, verbose: bool = True):
    """Load every image from one configured split folder into RAM."""
    folder = _resolve_folder(data_root, folder_name)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"[{split_name}] folder not found: {folder}")

    paths = _list_images(folder, extensions)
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


class ImageDataset(Dataset):
    """Yields single images as float tensors in [0,1], CHW.

    Cover/secret pairing happens at batch level (see split_cover_secret).
    """

    def __init__(self, images, patch_size: int = 256, train: bool = True):
        self.images = images
        self.patch_size = int(patch_size)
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
        img = self._crop(self.images[idx])
        if self.train:
            if random.random() < 0.5:
                img = img[:, ::-1]
            if random.random() < 0.5:
                img = img[::-1]
        return torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0


def split_cover_secret(batch: torch.Tensor):
    """Split a batch in half: first half -> cover, second half -> secret.

    If the batch size is odd (possible for a final, non-dropped evaluation
    batch), the extra sample is discarded so both halves are equal length.
    """
    half = batch.shape[0] // 2
    return batch[:half], batch[half:2 * half]
