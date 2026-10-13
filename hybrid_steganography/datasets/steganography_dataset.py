from pathlib import Path
from typing import List, Tuple

from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def get_image_files(directory: str) -> List[Path]:
    """
    Recursively collect supported image files from a directory.
    """

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {directory}"
        )

    files = [
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    files.sort()

    return files


class SteganographyDataset(Dataset):
    """
    Dataset for cover-secret image pairs.

    Each sample returns:

        cover  -> Tensor [3, 256, 256]
        secret -> Tensor [3, 256, 256]
    """

    def __init__(
        self,
        cover_dir: str,
        secret_dir: str,
        image_size: int = 256,
        training: bool = True,
    ):
        self.cover_files = get_image_files(cover_dir)
        self.secret_files = get_image_files(secret_dir)

        if len(self.cover_files) == 0:
            raise RuntimeError(
                f"No cover images found in: {cover_dir}"
            )

        if len(self.secret_files) == 0:
            raise RuntimeError(
                f"No secret images found in: {secret_dir}"
            )

        self.image_size = image_size
        self.training = training
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return max(
            len(self.cover_files),
            len(self.secret_files),
        )

    def _load_image(self, path: Path) -> Image.Image:
        """
        Load an image and convert it to RGB.
        """

        try:
            image = Image.open(path).convert("RGB")
        except Exception as error:
            raise RuntimeError(
                f"Could not load image: {path}"
            ) from error

        return image

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return one cover-secret pair.
        """

        cover_index = index % len(self.cover_files)
        secret_index = index % len(self.secret_files)

        cover_path = self.cover_files[cover_index]
        secret_path = self.secret_files[secret_index]

        cover = self._load_image(cover_path)
        secret = self._load_image(secret_path)

        cover = self.transform(cover)
        secret = self.transform(secret)

        return {"cover": cover, "secret": secret,
            "cover_path": str(cover_path), "secret_path": str(secret_path)}