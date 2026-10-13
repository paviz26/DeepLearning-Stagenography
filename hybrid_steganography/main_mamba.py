"""
Hybrid Image Steganography
Main Entry Point

Pipeline:
    1. Load configuration
    2. Check environment
    3. Prepare DIV2K dataset
    4. Load datasets
    5. Build model
    6. Train model
    7. Apply robustness attacks
    8. Evaluate metrics
    9. Generate plots and results

Current dataset:
    DIV2K HR

Dataset split:
    700 training images
    100 test images
    100 validation images

Training augmentation:
    Enabled

Validation augmentation:
    Disabled

Test augmentation:
    Disabled
"""

from pathlib import Path
import sys
import yaml
import torch


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CONFIG_PATH = PROJECT_ROOT / "config.yaml"


# ============================================================
# CONFIGURATION
# ============================================================

def load_config():
    """
    Load project configuration from config.yaml.
    """

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Configuration file not found:\n{CONFIG_PATH}"
        )

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    if config is None:
        raise ValueError(
            "config.yaml is empty."
        )

    config["project_root"] = str(PROJECT_ROOT)

    return config


# ============================================================
# ENVIRONMENT
# ============================================================

def setup_environment(config):
    """
    Select CPU/GPU device based on configuration
    and hardware availability.
    """

    device_config = config.get(
        "device",
        {}
    )

    requested_device = device_config.get(
        "type",
        "auto"
    )

    if requested_device == "cpu":

        device = torch.device("cpu")

    elif requested_device == "cuda":

        if not torch.cuda.is_available():

            print(
                "\nWARNING: CUDA requested but "
                "CUDA is not available."
            )

            print("Falling back to CPU.")

            device = torch.device("cpu")

        else:

            device = torch.device("cuda")

    else:

        if torch.cuda.is_available():

            device = torch.device("cuda")

        else:

            device = torch.device("cpu")

    return device


# ============================================================
# RANDOM SEED
# ============================================================

def set_seed(config):
    """
    Set random seeds for reproducibility.
    """

    seed = config.get("project", {}).get("seed", 42)

    import random

    random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    print(f"Random seed: {seed}")


# ============================================================
# ENVIRONMENT INFORMATION
# ============================================================

def print_environment(device):
    """
    Print hardware/software information.
    """

    print()
    print("=" * 60)
    print("ENVIRONMENT")
    print("=" * 60)

    print(
        f"PyTorch        : {torch.__version__}"
    )

    print(
        f"CUDA available : "
        f"{torch.cuda.is_available()}"
    )

    print(
        f"Selected device: {device}"
    )

    if torch.cuda.is_available():

        print(
            f"GPU            : "
            f"{torch.cuda.get_device_name(0)}"
        )

    print("=" * 60)


# ============================================================
# DATASET
# ============================================================

def prepare_dataset(config):
    """
    Prepare the DIV2K dataset.

    This function calls the dataset preparation
    module rather than duplicating dataset logic here.
    """

    print()
    print("=" * 60)
    print("DATASET PREPARATION")
    print("=" * 60)

    try:

        from datasets.prepare_div2k import main as prepare_div2k

        prepare_div2k()

    except ImportError as error:

        print(
            "\nDataset preparation module could not "
            "be imported."
        )

        print(error)

        raise


def generate_test_visualizations(model, test_loader, config, device):
    """Save a complete qualitative comparison for every test sample."""
    from visualization.image_results import visualize_results
    visualize_results(model, test_loader, config, device)


# ============================================================
# DATASET LOADING
# ============================================================

def load_datasets(config):
    """
    Load train, validation and test datasets.

    This will be connected to the actual DataLoader
    implementation in the next stage.
    """

    print()
    print("=" * 60)
    print("DATASET LOADING")
    print("=" * 60)

    try:

        from datasets.dataloader import (
            create_dataloaders
        )

        train_loader, val_loader, test_loader = (
            create_dataloaders(config)
        )

        print(
            f"Train batches      : "
            f"{len(train_loader)}"
        )

        print(
            f"Validation batches : "
            f"{len(val_loader)}"
        )

        print(
            f"Test batches       : "
            f"{len(test_loader)}"
        )

        return (
            train_loader,
            val_loader,
            test_loader
        )

    except ImportError as error:
        raise RuntimeError("Dataset loader could not be imported.") from error


# ============================================================
# MODEL
# ============================================================

def build_model(config, device):
    """
    Build the final hybrid steganography model.

    Planned architecture:

        Cover Image
             +
        Secret Image
             |
             v
        CSPNet Encoder
             |
             v
        Mamba Feature Mapping
             |
             v
        Stego Image
             |
        Distortion / Attack
             |
             v
        INN / Decoder
             |
             v
        Recovered Secret
    """

    print()
    print("=" * 60)
    print("MODEL")
    print("=" * 60)

    try:

        from models.hybrid_steganography import (
            HybridSteganography
        )

        model = HybridSteganography(
            config=config
        )

        model = model.to(device)

        total_parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        print(
            f"Total parameters     : "
            f"{total_parameters:,}"
        )

        print(
            f"Trainable parameters : "
            f"{trainable_parameters:,}"
        )

        return model

    except ImportError as error:
        raise RuntimeError("Model could not be constructed.") from error


# ============================================================
# TRAINING
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    config,
    device
):
    """
    Train the model.

    The final trainer will include:

        - Training loss
        - Validation loss
        - Early stopping
        - Patience
        - Best model checkpoint
        - Epoch timing
        - Convergence tracking
        - Loss history
    """

    print()
    print("=" * 60)
    print("TRAINING")
    print("=" * 60)

    if model is None:

        print(
            "Model not available. "
            "Training skipped."
        )

        return None

    if train_loader is None:

        print(
            "Training DataLoader not available."
        )

        return None

    try:

        from training.trainer import Trainer

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            device=device
        )

        history = trainer.train()

        return history

    except ImportError as error:
        raise RuntimeError("Training module could not be imported.") from error


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    model,
    test_loader,
    config,
    device
):
    """
    Evaluate the trained model.

    Metrics to be calculated:

        Capacity:
            - BPP

        Visual quality:
            - PSNR
            - SSIM
            - LPIPS

        Secret recovery:
            - Secret PSNR
            - RMSE
            - MAE
            - NCC

        Robustness:
            - Recovery accuracy
            - Robustness percentage

        Computational:
            - Parameter count
            - Training time
            - Epoch count
            - Convergence speed
    """

    print()
    print("=" * 60)
    print("EVALUATION")
    print("=" * 60)

    if model is None:

        print(
            "Model not available. "
            "Evaluation skipped."
        )

        return None

    if test_loader is None:

        print(
            "Test DataLoader not available."
        )

        return None

    try:

        from evaluation.evaluate import evaluate

        results = evaluate(
            model=model,
            test_loader=test_loader,
            config=config,
            device=device
        )

        return results

    except ImportError as error:
        raise RuntimeError("Evaluation module could not be imported.") from error


# ============================================================
# VISUALIZATION
# ============================================================

def generate_plots(history, config):
    """
    Generate training plots.

    Planned plots:

        1. Training vs validation loss
        2. Component losses
        3. Convergence curve
        4. Metric comparison
        5. Robustness comparison
    """

    print()
    print("=" * 60)
    print("VISUALIZATION")
    print("=" * 60)

    if history is None:

        print(
            "Training history unavailable."
        )

        return

    try:

        from visualization.plot_training import (
            plot_training_history
        )

        plot_training_history(
            history=history,
            config=config
        )

    except ImportError:

        print(
            "Visualization module is not implemented yet."
        )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print()
    print("=" * 60)
    print("HYBRID IMAGE STEGANOGRAPHY")
    print("=" * 60)

    print(
        f"Project root:\n{PROJECT_ROOT}"
    )

    # --------------------------------------------------------
    # 1. Load configuration
    # --------------------------------------------------------

    print()
    print("[1/7] Loading configuration...")

    config = load_config()

    print(
        f"Configuration loaded from:\n"
        f"{CONFIG_PATH}"
    )

    # --------------------------------------------------------
    # 2. Environment
    # --------------------------------------------------------

    print()
    print("[2/7] Setting up environment...")

    set_seed(config)

    device = setup_environment(config)

    print_environment(device)

    # --------------------------------------------------------
    # 3. Dataset preparation
    # --------------------------------------------------------

    print()
    print("[3/7] Preparing dataset...")

    prepare_dataset(config)

    # --------------------------------------------------------
    # 4. Dataset loading
    # --------------------------------------------------------

    print()
    print("[4/7] Loading datasets...")

    (
        train_loader,
        val_loader,
        test_loader
    ) = load_datasets(config)

    # --------------------------------------------------------
    # 5. Build model
    # --------------------------------------------------------

    print()
    print("[5/7] Building model...")

    model = build_model(
        config=config,
        device=device
    )

    # --------------------------------------------------------
    # 6. Training
    # --------------------------------------------------------

    print()
    print("[6/7] Training model...")

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device
    )

    # --------------------------------------------------------
    # 7. Evaluation
    # --------------------------------------------------------

    print()
    print("[7/7] Evaluating model...")

    results = evaluate_model(
        model=model,
        test_loader=test_loader,
        config=config,
        device=device
    )

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    generate_plots(
        history=history,
        config=config
    )

    generate_test_visualizations(
        model=model,
        test_loader=test_loader,
        config=config,
        device=device
    )

    # --------------------------------------------------------
    # Final message
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("PIPELINE FINISHED")
    print("=" * 60)

    if results is not None:

        print("\nEvaluation results:")

        for metric, value in results.items():

            print(
                f"{metric}: {value}"
            )

    print()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()