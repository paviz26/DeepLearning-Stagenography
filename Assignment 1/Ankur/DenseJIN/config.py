from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class DenseJINConfig:
    """Defaults reported for DenseJIN; all paper-unspecified widths are explicit."""
    dataset_dir: str = str(Path(__file__).parents[3] / "dataset" / "DIV2K" / "DIV2K_train_LR_bicubic_X2" / "DIV2K_train_LR_bicubic" / "X2")
    results_dir: str = str(Path(__file__).parent / "results")
    image_size: int = 128
    patch_size: int = 128
    batch_size: int = 8
    num_workers: int = 4
    iterations: int = 500_000
    epochs: int = 1  # optional epoch cap for small/debug runs
    num_blocks: int = 8
    image_channels: int = 3
    dense_growth: int = 32
    dense_layers: int = 4
    nium_base_channels: int = 32
    clamp: float = 1.0
    lr: float = 10 ** -4.5
    weight_decay: float = 0.0
    lr_halve_every: int = 10_000
    lambda_emb: float = 10.0
    lambda_ext: float = 1.0
    lambda_freq: float = 10.0
    distance: str = "l1"
    seed: int = 42
    device: str = "auto"
    use_amp: bool = True
    amp_dtype: str = "float16"  # "float16" or "bfloat16"
    checkpoint: str = ""
    save_every: int = 1_000
    debug_shapes: bool = False

    def asdict(self):
        return asdict(self)

