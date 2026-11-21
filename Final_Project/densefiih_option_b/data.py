from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import random


class PairedImageDataset(Dataset):
    def __init__(self, cover_dir, secret_dir, image_size=256,
                 extensions=(".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        self.cover_dir = Path(cover_dir)
        self.secret_dir = Path(secret_dir)
        if not self.cover_dir.exists() or not self.secret_dir.exists():
            raise FileNotFoundError(
                f"Missing paired directories: {self.cover_dir} or {self.secret_dir}"
            )
        exts = {e.lower() for e in extensions}
        covers = {p.name: p for p in self.cover_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in exts}
        secrets = {p.name: p for p in self.secret_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in exts}
        names = sorted(set(covers) & set(secrets))
        if not names:
            raise RuntimeError(
                f"No matching filenames in {self.cover_dir} and {self.secret_dir}"
            )
        self.pairs = [(covers[n], secrets[n]) for n in names]
        self.image_size = image_size

    def __len__(self):
        return len(self.pairs)

    def _load(self, path):
        image = Image.open(path).convert("RGB")
        image = TF.resize(image, [self.image_size, self.image_size],
                          interpolation=TF.InterpolationMode.BICUBIC)
        return TF.to_tensor(image)

    def __getitem__(self, idx):
        cover_path, secret_path = self.pairs[idx]
        cover, secret = self._load(cover_path), self._load(secret_path)
        # Paired horizontal/vertical flips preserve alignment within each pair.
        if random.random() < 0.5:
            cover, secret = TF.hflip(cover), TF.hflip(secret)
        if random.random() < 0.5:
            cover, secret = TF.vflip(cover), TF.vflip(secret)
        return {"cover": cover, "secret": secret, "name": cover_path.stem}
