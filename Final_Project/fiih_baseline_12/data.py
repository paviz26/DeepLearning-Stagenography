"""Random-crop image dataset (paper: 224x224 random crops). Works for DIV2K, COCO, ImageNet...
All dataset settings (extensions, crop size, crops per image, augmentation, seeds) come from
config.yaml.
"""
import glob
import math
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import get_config


def __getattr__(name):
    """Compatibility alias for older code, resolved from the active config on access."""
    if name == "EXTS":
        return tuple(get_config().data.extensions)
    raise AttributeError(name)


def _resample(name):
    return getattr(Image, str(name).upper(), Image.BICUBIC)


def list_images(root):
    files = []
    for e in get_config().data.extensions:
        files += glob.glob(os.path.join(root, "**", f"*.{e}"), recursive=True)
        files += glob.glob(os.path.join(root, "**", f"*.{e.upper()}"), recursive=True)
    return sorted(set(files))


class CropDataset(Dataset):
    """Each image yields `crops_per_image` crops per epoch. DIV2K has only 800 train images,
    so use e.g. crops_per_image=16 to get a reasonably long epoch. train=False gives fixed,
    reproducible crops (for validation / evaluation)."""

    def __init__(self, root, size=None, crops_per_image=None, train=True, seed=None):
        cfg = get_config().data
        self.files = list_images(root)
        assert self.files, f"no images found under {root}"
        self.size = cfg.crop_size if size is None else size
        self.cpi = cfg.crops_per_image if crops_per_image is None else crops_per_image
        self.train = train
        self.seed = cfg.val_seed if seed is None else seed
        self.cfg = cfg

    def __len__(self):
        return len(self.files) * self.cpi

    def __getitem__(self, i):
        img = Image.open(self.files[i // self.cpi]).convert("RGB")
        w, h = img.size
        s = self.size
        if min(w, h) < s:
            f = s / min(w, h)
            img = img.resize((math.ceil(w * f), math.ceil(h * f)), _resample(self.cfg.resize_mode))
            w, h = img.size
        if self.train:
            x, y = random.randint(0, w - s), random.randint(0, h - s)
        else:
            rng = np.random.default_rng(self.seed + i)
            x, y = int(rng.integers(0, w - s + 1)), int(rng.integers(0, h - s + 1))
        crop = img.crop((x, y, x + s, y + s))
        aug = self.cfg.augmentation
        if self.train and aug.horizontal_flip and random.random() < aug.horizontal_flip_prob:
            crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
        if self.train and aug.vertical_flip and random.random() < aug.vertical_flip_prob:
            crop = crop.transpose(Image.FLIP_TOP_BOTTOM)
        arr = np.asarray(crop, dtype=np.float32) / self.cfg.normalization_scale
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_all(root, size=None, n=None):
    """All fixed crops of a folder as one (N,3,H,W) tensor (one crop per image)."""
    cfg = get_config().data
    size = cfg.crop_size if size is None else size
    n = cfg.max_images or None if n is None else n
    ds = CropDataset(root, size, crops_per_image=cfg.val_crops_per_image, train=False)
    n = len(ds) if n is None else min(n, len(ds))
    return torch.stack([ds[i] for i in range(n)])
