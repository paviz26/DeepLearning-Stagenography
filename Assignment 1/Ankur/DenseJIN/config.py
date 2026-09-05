"""DenseJIN configuration.

Paper-specified values are marked [PAPER]. Implementation assumptions are marked [IMPL].
"""
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class DenseJINConfig:
    """DenseJIN training configuration.

    All paper-specified values use exact paper defaults.
    Implementation assumptions are documented explicitly.
    """
    # Dataset
    dataset_dir: str = str(
        Path(__file__).parents[3] / "dataset" / "DIV2K" / "DIV2K_train_HR"
    )
    results_dir: str = str(Path(__file__).parent / "results")

    # [PAPER] Image/patch size: 128x128 training patches
    image_size: int = 128
    patch_size: int = 128

    # [PAPER] Batch size: 8
    batch_size: int = 8

    # [IMPL] Number of data loading workers
    num_workers: int = 4
    max_iterations: int = 500_000
    num_blocks: int = 8
    image_channels: int = 3
    dense_growth: int = 32
    dense_layers: int = 4
    nium_base_channels: int = 32

    # [IMPL] Clamp value for affine coupling sigmoid scaling
    clamp: float = 1.0

    # [PAPER] Initial learning rate: 10^{-4.5} ≈ 3.162e-5
    lr: float = 10 ** -4.5

    # [IMPL] Weight decay (paper does not specify)
    weight_decay: float = 0.0
    lr_halve_every: int = 10_000
    lambda_emb: float = 10.0
    lambda_ext: float = 1.0
    lambda_freq: float = 10.0
    distance: str = "l1"
    seed: int = 42
    device: str = "auto"

    # [IMPL] AMP is OFF by default for correctness validation
    use_amp: bool = False
    amp_dtype: str = "float16"  # "float16" or "bfloat16"

    # Checkpoint
    checkpoint: str = ""

    save_every: int = 5_000

    sample_every: int = 1_000
    log_every: int = 100

    val_every: int = 1_000
    debug_shapes: bool = False

    gradient_clip_norm: float = 0.0  # 0 = disabled

    def asdict(self):
        return asdict(self)
