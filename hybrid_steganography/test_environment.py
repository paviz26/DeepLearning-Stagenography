from pathlib import Path

import torch
import yaml

from utils.device import get_device
from utils.seed import set_seed


# Project root = folder containing this script
PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def main():
    print("=" * 50)
    print("Environment Check")
    print("=" * 50)

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("Project root:", PROJECT_ROOT)
    print("Config path:", CONFIG_PATH)
    print("Config exists:", CONFIG_PATH.exists())

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"config.yaml was not found at:\n{CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    set_seed(config["project"]["seed"])

    device = get_device(config["device"]["type"])

    print("Selected device:", device)

    x = torch.randn(
        2,
        3,
        256,
        256,
        device=device
    )

    print("Test tensor shape:", x.shape)
    print("Environment check successful.")


if __name__ == "__main__":
    main()