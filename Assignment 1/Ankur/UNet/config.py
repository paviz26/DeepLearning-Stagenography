from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Config:
    DATASET_DIR: str = str(
        Path(
            __file__).parent.parent.parent.parent / "dataset" / "DIV2K" / "DIV2K_train_LR_bicubic_X2" / "DIV2K_train_LR_bicubic/X2")
    IMAGE_SIZE: int = 128
    BLOCK_SIZE: int = 8
    BATCH_SIZE: int = 4
    # Keep the default portable.  Multiprocessing workers can fail in
    # notebooks, IDEs, containers, and restricted environments.
    NUM_WORKERS: int = 4
    # Keep the complete source-image dataset on the GPU as uint8 tensors.
    # This is intended for GPUs with enough free VRAM for the full dataset.
    PRELOAD_DATA_TO_VRAM: bool = True
    EPOCHS: int = 100
    LEARNING_RATE: float = 1e-4
    WEIGHT_DECAY: float = 1e-5
    ALPHA: float = 0.10
    LAMBDA_SECRET: float = 1.0
    LAMBDA_COVER: float = 1.0
    BASE_CHANNELS: int = 32
    SEED: int = 42
    USE_ATTACKS: bool = False
    ATTACK_PROBABILITY: float = 0.5
    SAVE_SAMPLE_EVERY: int = 5
    NUM_VAL_SAMPLES: int = 8
    BEST_METRIC: str = "secret_psnr"
    CHECKPOINT_DIR: str = str(Path(__file__).parent / "results" / "checkpoints")
    RESULTS_DIR: str = str(Path(__file__).parent / "results")
    PLOTS_DIR: str = str(Path(__file__).parent / "results" / "plots")
    SAMPLES_DIR: str = str(Path(__file__).parent / "results" / "samples")
    METRICS_CSV: str = str (Path(__file__).parent / "results"/"metrics.csv")
    RESUME: str = ""
    # Compilation is opt-in because it has substantial startup overhead on CPU
    # and is not available in every PyTorch installation.
    ENABLE_COMPILE: bool = False

    # Middle-frequency JPEG-like/DCT mask. DC coefficient (0, 0) is excluded.
    DCT_COEFFS: tuple = (
        (1, 2), (2, 1), (2, 2), (2, 3), (3, 2), (3, 3)
    )


CFG = Config()


def config_dict():
    return asdict(CFG)

if __name__ == "__main__":
    CFG = Config()
    print(CFG.CHECKPOINT_DIR)
    print(CFG.DATASET_DIR)
    print(CFG.PLOTS_DIR)
    print(CFG.RESULTS_DIR)
    print(CFG.SAMPLES_DIR)