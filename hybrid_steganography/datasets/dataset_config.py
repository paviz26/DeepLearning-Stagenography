from dataclasses import dataclass


@dataclass
class DatasetConfig:
    """
    Dataset configuration.

    To change these values when the final dataset organization
    is decided. No dataset-processing code needs to change.
    """

    cover_train_dir: str
    cover_val_dir: str
    cover_test_dir: str

    secret_train_dir: str
    secret_val_dir: str
    secret_test_dir: str

    image_size: int = 256

    use_random_crop: bool = True
    use_horizontal_flip: bool = True

    normalize: bool = True