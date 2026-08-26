"""Generic paired-image dataset utilities for image-to-image steganography."""
from pathlib import Path
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class ImagePairDataset(Dataset):
    def __init__(self, paths, image_size=128, train=False, seed=42):
        self.paths, self.image_size, self.train, self.seed = list(paths), image_size, train, seed
        if len(self.paths) < 2: raise ValueError("A split must contain at least two images.")
    def __len__(self): return len(self.paths)
    def __getitem__(self, index):
        other = random.randrange(len(self.paths)-1) if self.train else (index+1) % len(self.paths)
        if self.train and other >= index: other += 1
        return self._load(self.paths[index]), self._load(self.paths[other])
    def _load(self, path):
        with Image.open(path) as opened: image = opened.convert("RGB")
        w, h = image.size
        if min(w, h) < self.image_size: image = TF.resize(image, [max(h, self.image_size), max(w, self.image_size)]); w, h = image.size
        i = random.randint(0, h-self.image_size) if self.train else (h-self.image_size)//2
        j = random.randint(0, w-self.image_size) if self.train else (w-self.image_size)//2
        image = TF.crop(image, i, j, self.image_size, self.image_size)
        if self.train and random.random() < .5: image = TF.hflip(image)
        return TF.to_tensor(image)


class DeviceResidentImagePairDataset(ImagePairDataset):
    """Generic paired-image dataset with optional compact uint8 device cache."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs); self._images = None; self._device = None
    @property
    def is_device_resident(self): return self._images is not None
    @property
    def resident_bytes(self): return 0 if self._images is None else sum(x.numel()*x.element_size() for x in self._images)
    def preload_to(self, device):
        device=torch.device(device)
        if self._images is not None:
            if device != self._device: raise RuntimeError(f"Dataset is already resident on {self._device}.")
            return self
        self._images=[]
        for path in self.paths:
            with Image.open(path) as opened: image=opened.convert("RGB")
            w,h=image.size
            if min(w,h) < self.image_size: image=TF.resize(image,[max(h,self.image_size),max(w,self.image_size)])
            self._images.append(TF.pil_to_tensor(image).to(device))
        self._device=device; return self
    def _resident_crop(self, index):
        image=self._images[index]; _,h,w=image.shape
        i=random.randint(0,h-self.image_size) if self.train else (h-self.image_size)//2
        j=random.randint(0,w-self.image_size) if self.train else (w-self.image_size)//2
        image=image[:,i:i+self.image_size,j:j+self.image_size]
        if self.train and random.random() < .5: image=torch.flip(image,(2,))
        return image.float().div(255)
    def __getitem__(self,index):
        other=random.randrange(len(self.paths)-1) if self.train else (index+1)%len(self.paths)
        if self.train and other >= index: other += 1
        if self._images is not None: return self._resident_crop(index),self._resident_crop(other)
        return super().__getitem__(index)


def split_image_paths(root, seed=42, train_ratio=.8, val_ratio=.1):
    paths = sorted(p for p in Path(root).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if len(paths) < 10: raise FileNotFoundError(f"Expected at least 10 images in {root}, found {len(paths)}.")
    random.Random(seed).shuffle(paths); n = len(paths); nt, nv = int(n*train_ratio), int(n*val_ratio)
    return paths[:nt], paths[nt:nt+nv], paths[nt+nv:]
