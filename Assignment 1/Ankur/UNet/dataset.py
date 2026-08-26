from pathlib import Path
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class DIV2KPairDataset(Dataset):
    """Dynamically creates cover/secret pairs from one fixed image split.

    ``preload_to`` keeps the source images as uint8 tensors on the requested
    device.  Cropping, flipping, and uint8-to-float conversion then happen
    when a sample is requested, so the full dataset is not duplicated as
    float32 data just to avoid host-to-device transfers during training.
    """
    def __init__(self, paths, image_size=128, train=False, seed=42):
        self.paths = list(paths)
        self.image_size = image_size
        self.train = train
        self.seed = seed
        self._images = None
        self._device = None
        if len(self.paths) < 2:
            raise ValueError("A split must contain at least two images.")

    def __len__(self):
        return len(self.paths)

    @property
    def is_device_resident(self):
        return self._images is not None

    @property
    def resident_bytes(self):
        if self._images is None:
            return 0
        return sum(image.numel() * image.element_size() for image in self._images)

    def preload_to(self, device):
        """Load all source images onto ``device`` as compact uint8 tensors."""
        device = torch.device(device)
        if self._images is not None:
            if self._device != device:
                raise RuntimeError(f"Dataset is already resident on {self._device}.")
            return self

        images = []
        for path in self.paths:
            with Image.open(path) as source:
                image = source.convert("RGB")
                w, h = image.size
                if w < self.image_size or h < self.image_size:
                    image = TF.resize(image, [max(self.image_size, h), max(self.image_size, w)])
                # pil_to_tensor preserves uint8, using one quarter of the VRAM
                # that TF.to_tensor would require for cached source images.
                images.append(TF.pil_to_tensor(image).to(device))

        self._images = images
        self._device = device
        return self

    def _load(self, path):
        img = Image.open(path).convert("RGB")
        w, h = img.size
        if w < self.image_size or h < self.image_size:
            img = TF.resize(img, [max(self.image_size, h), max(self.image_size, w)])
            w, h = img.size
        if self.train:
            i = random.randint(0, h - self.image_size)
            j = random.randint(0, w - self.image_size)
        else:
            i = (h - self.image_size) // 2
            j = (w - self.image_size) // 2
        img = TF.crop(img, i, j, self.image_size, self.image_size)
        if self.train and random.random() < 0.5:
            img = TF.hflip(img)
        return TF.to_tensor(img)

    def _load_resident(self, idx):
        image = self._images[idx]
        _, h, w = image.shape
        if self.train:
            i = random.randint(0, h - self.image_size)
            j = random.randint(0, w - self.image_size)
        else:
            i = (h - self.image_size) // 2
            j = (w - self.image_size) // 2
        image = image[:, i:i + self.image_size, j:j + self.image_size]
        if self.train and random.random() < 0.5:
            image = torch.flip(image, dims=(2,))
        return image.to(dtype=torch.float32).div_(255)

    def _secret_index(self, idx):
        if self.train:
            return random.randrange(len(self.paths) - 1) + (0 if idx == len(self.paths)-1 else 1)
        # Deterministic cyclic pairing: secret != cover.
        return (idx + 1) % len(self.paths)

    def __getitem__(self, idx):
        sidx = self._secret_index(idx)
        if self.is_device_resident:
            return self._load_resident(idx), self._load_resident(sidx)
        return self._load(self.paths[idx]), self._load(self.paths[sidx])


def split_paths(root, seed=42, train_ratio=0.8, val_ratio=0.1):
    root = Path(root)
    paths = sorted([p for p in root.glob("*.png")])
    if not paths:
        paths = sorted([p for p in root.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    if len(paths) < 10:
        raise FileNotFoundError(f"Expected DIV2K images in {root}, found {len(paths)}.")
    g = random.Random(seed)
    g.shuffle(paths)
    n = len(paths)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return paths[:n_train], paths[n_train:n_train+n_val], paths[n_train+n_val:]
