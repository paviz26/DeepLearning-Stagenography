"""UNet compatibility imports for the generic paired-image dataset."""
from commons.dataset import DeviceResidentImagePairDataset, split_image_paths

DIV2KPairDataset = DeviceResidentImagePairDataset


def split_paths(root, seed=42, train_ratio=0.8, val_ratio=0.1):
    return split_image_paths(root, seed, train_ratio, val_ratio)
