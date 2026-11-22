"""Random-crop image dataset (paper: 224x224 random crops). Works for DIV2K, COCO, ImageNet..."""
import glob
import math
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

EXTS = ("png", "jpg", "jpeg", "bmp", "webp")


def list_images(root):
    root = os.path.expanduser(str(root))
    if os.path.isfile(root):
        suffix = os.path.splitext(root)[1].lower()
        if suffix == ".txt":
            base = os.path.dirname(os.path.abspath(root))
            with open(root, encoding="utf-8") as f:
                entries = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]
            return [p if os.path.isabs(p) else os.path.join(base, p) for p in entries]
        if suffix.lstrip(".") in EXTS:
            return [root]
    files = []
    for e in EXTS:
        files += glob.glob(os.path.join(root, "**", f"*.{e}"), recursive=True)
        files += glob.glob(os.path.join(root, "**", f"*.{e.upper()}"), recursive=True)
    return sorted(set(files))


class CropDataset(Dataset):
    """Each image yields `crops_per_image` crops per epoch. DIV2K has only 800 train images,
    so use e.g. crops_per_image=16 to get a reasonably long epoch. train=False gives fixed,
    reproducible crops (for validation / evaluation)."""

    def __init__(self, root, size=224, crops_per_image=8, train=True, seed=0):
        self.files = list_images(root)
        assert self.files, f"no images found under {root}"
        self.size, self.cpi, self.train, self.seed = size, crops_per_image, train, seed

    def __len__(self):
        return len(self.files) * self.cpi

    def __getitem__(self, i):
        img = Image.open(self.files[i // self.cpi]).convert("RGB")
        w, h = img.size
        s = self.size
        if min(w, h) < s:
            f = s / min(w, h)
            img = img.resize((math.ceil(w * f), math.ceil(h * f)), Image.BICUBIC)
            w, h = img.size
        if self.train:
            x, y = random.randint(0, w - s), random.randint(0, h - s)
        else:
            rng = np.random.default_rng(self.seed + i)
            x, y = int(rng.integers(0, w - s + 1)), int(rng.integers(0, h - s + 1))
        crop = img.crop((x, y, x + s, y + s))
        if self.train and random.random() < 0.5:
            crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_all(root, size=224, n=None):
    """All fixed crops of a folder as one (N,3,H,W) tensor (one crop per image)."""
    ds = CropDataset(root, size, crops_per_image=1, train=False)
    n = len(ds) if n is None else min(n, len(ds))
    return torch.stack([ds[i] for i in range(n)])
