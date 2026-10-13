import argparse
from datetime import datetime             
import json
from copy import deepcopy
from pathlib import Path
import random
import time

import torch
import yaml
from torch.utils.data import DataLoader

from datasets.cnn_dataset import create_cnn_dataloaders
from datasets.cnn_dataset import ShapeBatchSampler
from evaluation.cnn_evaluate import decoder_to_rgb, evaluate_cnn
from losses.steganography_loss import SteganographyLoss
from training.trainer import Trainer
from visualization.plot_training import plot_training_history


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config_cnn.yaml"


def load_config():
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"CNN configuration not found: {CONFIG_PATH}")
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"CNN configuration is empty or invalid: {CONFIG_PATH}")
    config["project_root"] = str(PROJECT_ROOT)
    return config


def set_seed(config):
    seed = int(config.get("project", {}).get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(config):
    requested = config.get("device", {}).get("type", "auto")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_run_outputs(config):
    results_root = PROJECT_ROOT / "results_cnn"
    results_root.mkdir(parents=True, exist_ok=True)
    run_manifest = results_root / "active_run.json"

    run_dir = None
    if run_manifest.is_file():
        with run_manifest.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        if not manifest.get("training_complete", False):
            candidate = Path(manifest["run_dir"])
            if candidate.is_dir():
                run_dir = candidate

    if run_dir is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = results_root / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {"run_dir": str(run_dir), "training_complete": False}
        temporary_manifest = run_manifest.with_name(run_manifest.name + ".tmp")
        with temporary_manifest.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
        temporary_manifest.replace(run_manifest)

    config["output"] = {
        "checkpoint_dir": str(run_dir / "checkpoints"),
        "metrics_dir": str(run_dir / "metrics"),
        "plots_dir": str(run_dir / "plots"),
    }
    return run_dir


def mark_run_complete(run_dir):
    run_manifest = PROJECT_ROOT / "results_cnn" / "active_run.json"
    temporary_manifest = run_manifest.with_name(run_manifest.name + ".tmp")
    with temporary_manifest.open("w", encoding="utf-8") as file:
        json.dump(
            {"run_dir": str(run_dir), "training_complete": True},
            file,
            indent=2,
        )
    temporary_manifest.replace(run_manifest)


def build_model(config, device):
    from models.cnn_steganography import CNNSteganography

    model = CNNSteganography(config).to(device)
    print("CNN model summary:")
    print(model)
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print(f"Trainable parameters: {trainable_parameters:,}")
    return model


def verify_model(model, device):
    model.train()
    cover = torch.rand(2, 3, 64, 64, device=device)
    secret = torch.rand_like(cover)
    output = model(cover, secret)
    stego = output["stego"]
    recovered = output["recovered_secret"]
    expected_shape = (2, 3, 64, 64)
    if tuple(stego.shape) != expected_shape:
        raise AssertionError(f"Unexpected stego shape: {tuple(stego.shape)}")
    if tuple(recovered.shape) != expected_shape:
        raise AssertionError(f"Unexpected recovered-secret shape: {tuple(recovered.shape)}")
    if not torch.isfinite(stego).all() or not torch.isfinite(recovered).all():
        raise AssertionError("Model output contains non-finite values.")
    if stego.min() < 0 or stego.max() > 1:
        raise AssertionError("Stego output must be in [0, 1].")
    if recovered.min() < -1 or recovered.max() > 1:
        raise AssertionError("Tanh decoder output must be in [-1, 1].")
    recovered_rgb = decoder_to_rgb(recovered)
    if recovered_rgb.min() < 0 or recovered_rgb.max() > 1:
        raise AssertionError("Mapped decoder output must be in [0, 1].")

    loss = SteganographyLoss()(
        cover=cover,
        stego=stego,
        secret=secret,
        recovered_secret=recovered,
    )["total"]
    if not torch.isfinite(loss):
        raise AssertionError("Dummy-batch loss is not finite.")
    secret_target = secret.mul(2.0).sub(1.0)
    matching_range_loss = torch.nn.functional.mse_loss(recovered, secret_target)
    if not torch.isclose(loss, matching_range_loss + torch.nn.functional.mse_loss(stego, cover)):
        raise AssertionError("Secret reconstruction loss does not use decoder range.")
    loss.backward()

    for index, block in enumerate(model.residual_blocks):
        gradient = block.conv1.weight.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise AssertionError(f"Residual CNN block {index + 1} has no finite gradient.")
    if any(
        "mamba" in module.__class__.__name__.lower()
        or "ssm" in module.__class__.__name__.lower()
        for module in model.modules()
    ):
        raise AssertionError("The active CNN model contains a Mamba/SSM module.")
    model.zero_grad(set_to_none=True)
    print(
        "Model verification passed: stego/recovery shapes "
        f"{expected_shape}, finite loss {loss.item():.6f}, "
        "residual gradients present, no Mamba/SSM modules."
    )


def _smoke_loader(dataset, batch_size, batch_count, seed):
    return DataLoader(
        dataset,
        batch_sampler=ShapeBatchSampler(
            dataset,
            batch_size,
            shuffle=False,
            seed=seed,
            max_batches=batch_count,
        ),
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


def run_smoke_test(train_loader, val_loader, config, device):
    smoke_config = deepcopy(config)
    smoke_config["training"] = deepcopy(config.get("training", {}))
    smoke_config["training"]["epochs"] = 1
    smoke_config["training"]["resume"] = False
    smoke_config["training"]["early_stopping"] = {
        "enabled": True,
        "patience": 1,
        "min_delta": 0.0,
    }
    output_root = Path(config["output"]["checkpoint_dir"]).parent
    smoke_root = output_root / "smoke"
    smoke_config["output"] = {
        "checkpoint_dir": str(smoke_root / "checkpoints"),
        "metrics_dir": str(smoke_root / "metrics"),
        "plots_dir": str(smoke_root / "plots"),
    }
    batches = int(config.get("smoke_test", {}).get("batches", 3))
    batch_size = int(config["data"]["loader"]["batch_size"])
    seed = int(config.get("project", {}).get("seed", 42))
    smoke_train = _smoke_loader(
        train_loader.dataset, batch_size, batches, seed
    )
    smoke_validation = _smoke_loader(
        val_loader.dataset, batch_size, batches, seed
    )

    model = build_model(smoke_config, device)
    verify_model(model, device)
    trainer = Trainer(
        model=model,
        train_loader=smoke_train,
        val_loader=smoke_validation,
        config=smoke_config,
        device=device,
    )
    history = trainer.train()
    plot_path = plot_training_history(history, smoke_config)
    checkpoint_path = Path(smoke_config["project_root"]) / smoke_config["output"][
        "checkpoint_dir"
    ] / "best_model.pth"
    if not checkpoint_path.is_file() or not plot_path.is_file():
        raise RuntimeError("Smoke test did not produce its best checkpoint and loss plot.")
    print(f"Smoke checkpoint: {checkpoint_path}")
    print(f"Smoke loss plot: {plot_path}")
    return history


def print_dataset_sample(train_loader):
    batch = next(iter(train_loader))
    cover = batch["cover"]
    secret = batch["secret"]
    if cover.ndim != 4 or cover.shape[1] != 3 or secret.shape != cover.shape:
        raise ValueError(
            f"Expected matching [B, 3, H, W] RGB tensors; got "
            f"{tuple(cover.shape)} and {tuple(secret.shape)}."
        )
    if not torch.isfinite(cover).all() or not torch.isfinite(secret).all():
        raise ValueError("Dataset sample contains non-finite pixel values.")
    print(
        f"Dataset sample: cover/secret={tuple(cover.shape)}, "
        f"range=[{min(cover.min().item(), secret.min().item()):.4f}, "
        f"{max(cover.max().item(), secret.max().item()):.4f}]"
    )


def main():
    parser = argparse.ArgumentParser(description="CNN steganography training")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify the CNN architecture on dummy RGB tensors without loading data.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one train/validation batch and verify checkpoint/plot generation.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate a specified CNN checkpoint on the test split.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="CNN checkpoint path required with --evaluate.",
    )
    args = parser.parse_args()

    config = load_config()
    run_dir = configure_run_outputs(config)
    set_seed(config)
    device = get_device(config)
    print(f"Device: {device}")

    model = build_model(config, device)
    verify_model(model, device)
    if args.verify_only:
        return

    train_loader, val_loader, test_loader = create_cnn_dataloaders(config)
    print(
        f"Pair counts: train={len(train_loader.dataset)}, "
        f"validation={len(val_loader.dataset)}, test={len(test_loader.dataset)}"
    )
    print_dataset_sample(train_loader)

    if args.evaluate:
        if args.checkpoint is None:
            raise ValueError("--evaluate requires --checkpoint with a CNN checkpoint path.")
        checkpoint_path = args.checkpoint.resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"CNN best checkpoint not found: {checkpoint_path}. "
                "Train the CNN model before evaluation."
            )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if "model_state_dict" not in checkpoint:
            raise ValueError(f"Invalid CNN checkpoint: {checkpoint_path}")
        model.load_state_dict(checkpoint["model_state_dict"])
        metrics = evaluate_cnn(model, test_loader, config, device)
        print(json.dumps(metrics, indent=2))
        return

    print(f"Fresh CNN run output: {run_dir}")
    latest_checkpoint = Path(config["output"]["checkpoint_dir"]) / "latest_model.pth"
    if latest_checkpoint.is_file():
        print(
            f"Resuming without repeating smoke test: {latest_checkpoint}",
            flush=True,
        )
    else:
        run_smoke_test(train_loader, val_loader, config, device)
    if args.smoke_test:
        print("CNN dataset smoke test passed; full training was not started.")
        return

    model = build_model(config, device)
    verify_model(model, device)
    start_time = time.perf_counter()
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
    )
    history = trainer.train()
    training_seconds = time.perf_counter() - start_time
    plot_path = plot_training_history(history, config)
    metrics = evaluate_cnn(model, test_loader, config, device)
    metrics["training_seconds"] = training_seconds
    metrics_path = (
        PROJECT_ROOT
        / config["output"]["metrics_dir"]
        / "evaluation_metrics.json"
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print(f"Training loss plot: {plot_path}")
    print(f"Evaluation metrics: {metrics_path}")
    print(json.dumps(metrics, indent=2))
    mark_run_complete(run_dir)


if __name__ == "__main__":
    main()
