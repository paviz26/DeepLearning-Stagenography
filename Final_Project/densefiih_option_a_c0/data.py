from pathlib import Path
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class DIV2KPairDataset(Dataset):
    """
    DIV2K folder-based loader. Each split is a flat directory of images.
    Cover and secret are sampled independently from that same split.
    """
    def __init__(self, image_dir, image_size, extensions, training=False,
                 random_crop=True, random_pair=False):
        self.image_dir = Path(image_dir)
        if not self.image_dir.exists():
            raise FileNotFoundError(f"DIV2K split directory not found: {self.image_dir}")
        ext = {e.lower() for e in extensions}
        self.paths = sorted(p for p in self.image_dir.rglob("*")
                            if p.is_file() and p.suffix.lower() in ext)
        if len(self.paths) < 2:
            raise RuntimeError(f"Need at least two images in {self.image_dir}; found {len(self.paths)}")
        self.image_size = int(image_size)
        self.training = training
        self.random_crop = random_crop
        self.random_pair = random_pair

    def __len__(self):
        return len(self.paths)

    def _read(self, path):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        size = self.image_size
        # Resize only if one side is too small; otherwise crop from native HR image.
        if min(w, h) < size:
            scale = size / min(w, h)
            image = image.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
        if self.random_crop:
            top = random.randint(0, image.height - size)
            left = random.randint(0, image.width - size)
            image = TF.crop(image, top, left, size, size)
        else:
            image = TF.center_crop(image, [size, size])
        return TF.to_tensor(image)

    def __getitem__(self, index):
        cover_idx = index
        if self.training and self.random_pair:
            secret_idx = random.randrange(len(self.paths) - 1)
            if secret_idx >= cover_idx:
                secret_idx += 1
        else:
            secret_idx = (cover_idx + 1) % len(self.paths)

        cover = self._read(self.paths[cover_idx])
        secret = self._read(self.paths[secret_idx])

        if self.training:
            if random.random() < 0.5:
                cover = TF.hflip(cover)
            if random.random() < 0.5:
                secret = TF.hflip(secret)
            if random.random() < 0.5:
                cover = TF.vflip(cover)
            if random.random() < 0.5:
                secret = TF.vflip(secret)

        return {
            "cover": cover,
            "secret": secret,
            "cover_name": self.paths[cover_idx].stem,
            "secret_name": self.paths[secret_idx].stem
        }
