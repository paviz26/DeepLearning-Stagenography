"""
config.py
==========
Single source of truth for every hyperparameter / path used by the
DenseJIN implementation (Duan et al., "DenseJIN: Dense Depth Image
Steganography Model With Joint Invertible and Noninvertible
Mechanisms", IEEE TCSVT 2025).

Edit the values below (or override them from the command line, see
train.py --help) instead of hard-coding numbers anywhere else in the
project.
"""

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    # `data_root` must contain the two folders below, exactly as they are
    # distributed by the DIV2K organizers.
    data_root: str = "./data"
    train_dir_name: str = "/run/media/ankur/Data/Ankur/Github/DeepLearning-Stagenography/dataset/DIV2K/prepared_ank/DIV2K_train_HR"
    test_dir_name: str = "/run/media/ankur/Data/Ankur/Github/DeepLearning-Stagenography/dataset/DIV2K/prepared_ank/DIV2K_test_HR_created"
    valid_dir_name: str = "//run/media/ankur/Data/Ankur/Github/DeepLearning-Stagenography/dataset/DIV2K/prepared_ank/DIV2K_valid_HR"

    # Everything the training run produces is written under `results_dir`
    results_dir: str = "./results"
    plots_dir: str = field(init=False)
    samples_dir: str = field(init=False)
    metrics_dir: str = field(init=False)
    checkpoints_dir: str = field(init=False)

    # Images are memory-mapped into RAM as uint8 (see dataset.py). Large
    # DIV2K images are optionally down-scaled on load to keep RAM usage
    # bounded; set to None to keep full resolution.
    max_side: int = 1024  # None -> keep original resolution

    # ------------------------------------------------------------------
    # Image / patch settings  (paper: 128x128 training patches, central
    # crop at test time)
    # ------------------------------------------------------------------
    patch_size: int = 128
    channels: int = 3

    # ------------------------------------------------------------------
    # Model architecture (Section III)
    # ------------------------------------------------------------------
    num_invertible_blocks: int = 8      # paper: "We use 8 embedding and
                                         # extracting blocks."
    dense_growth_rate: int = 32         # Table II
    dense_num_layers: int = 5           # Table II (Conv1..Conv5)
    clamp: float = 1.0                  # affine-coupling clamp factor "alpha"
    unet_base_channels: int = 64        # Fig. 4, first encoder stage width

    # ------------------------------------------------------------------
    # Optimisation (Section IV-A-2, Implementation Details)
    # ------------------------------------------------------------------
    batch_size: int = 8                 # paper mini-batch size
    epochs: int = 300                   # user-facing outer loop; training
                                         # additionally stops at
                                         # `total_iterations` if reached first
    total_iterations: int = 500_000     # paper: 500K iterations
    lr: float = 10 ** -4.5              # paper initial learning rate
    lr_halve_every: int = 10_000        # paper: halved every 10K iters
    weight_decay: float = 0.0

    lambda_emb: float = 10.0            # paper weight for L_emb
    lambda_ext: float = 1.0             # paper weight for L_ext
    lambda_freq: float = 10.0           # paper weight for L_freq
    norm_type: str = "l2"               # paper: ell_1 or ell_2 norm, l2 default

    # ------------------------------------------------------------------
    # Robustness distortion pipeline (noise layer, see distortions.py)
    # Inserted between the embedding network's stego output and the
    # extraction network's input, during training only — the same
    # placement used by HiDDeN / Paper 4 (MRIN)'s dynamic noise layer.
    # ------------------------------------------------------------------
    use_distortion_pipeline: bool = True
    attack_jpeg: bool = False
    attack_gaussian_noise: bool = True
    attack_blur: bool = True
    attack_resize: bool = True

    def attack_config_dict(self) -> dict:
        """Shape expected by distortions.DistortionPipeline(config=...):
        a dict with a top-level "attacks" key, read via .get(...)."""
        return {
            "attacks": {
                "jpeg": self.attack_jpeg,
                "gaussian_noise": self.attack_gaussian_noise,
                "blur": self.attack_blur,
                "resize": self.attack_resize,
            }
        }

    # ------------------------------------------------------------------
    # Mixed precision  (requirement: use float16 during training)
    # ------------------------------------------------------------------
    use_amp: bool = True
    amp_dtype: str = "float16"

    # ------------------------------------------------------------------
    # Data loading — "load all images into RAM and then train"
    # ------------------------------------------------------------------
    load_to_ram: bool = True
    num_workers: int = 1
    pin_memory: bool = True

    # ------------------------------------------------------------------
    # Checkpointing / resuming
    # ------------------------------------------------------------------
    resume: bool = True                 # auto-resume from last checkpoint
    checkpoint_every_epoch: int = 1

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    device: str = "cuda"
    seed: int = 42
    log_every_iters: int = 50
    num_sample_images: int = 4          # how many val samples to dump / epoch

    def __post_init__(self):
        self.plots_dir = os.path.join(self.results_dir, "plots")
        self.samples_dir = os.path.join(self.results_dir, "samples")
        self.metrics_dir = os.path.join(self.results_dir, "metrics")
        self.checkpoints_dir = os.path.join(self.results_dir, "checkpoints")

    def make_dirs(self):
        for d in (self.results_dir, self.plots_dir, self.samples_dir,
                  self.metrics_dir, self.checkpoints_dir):
            os.makedirs(d, exist_ok=True)


def get_config() -> Config:
    """Return the default configuration. Import and mutate this object
    (or edit the class body above) to change any setting."""
    return Config()
