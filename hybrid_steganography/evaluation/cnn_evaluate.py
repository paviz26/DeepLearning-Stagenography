import json
import time
from pathlib import Path

import torch

from attacks.distortions import DistortionPipeline
from metrics.image_metrics import ncc, psnr, ssim


def decoder_to_rgb(decoded):
    """Map tanh decoder output from [-1, 1] to RGB image range [0, 1]."""
    return decoded.add(1.0).div(2.0).clamp(0.0, 1.0)


def _recovery_metrics(recovered, secret):
    difference = recovered - secret
    return {
        "psnr": float(psnr(recovered, secret).item()),
        "ssim": float(ssim(recovered, secret).item()),
        "rmse": float(torch.sqrt(torch.mean(difference.square())).item()),
        "mae": float(torch.mean(difference.abs()).item()),
        "ncc": float(ncc(recovered, secret).item()),
    }


@torch.no_grad()
def evaluate_cnn(model, test_loader, config, device):
    model.eval()
    attacks = DistortionPipeline(config)
    attack_functions = {}
    if attacks.noise_enabled:
        attack_functions["gaussian_noise"] = attacks.gaussian_noise
    if attacks.blur_enabled:
        attack_functions["blur"] = attacks.blur
    if attacks.resize_enabled:
        attack_functions["resize"] = attacks.resize_attack
    attack_functions["composite"] = attacks.apply

    totals = {}
    sample_count = 0
    inference_seconds = 0.0
    for batch in test_loader:
        cover = batch["cover"].to(device)
        secret = batch["secret"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        output = model(cover, secret)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds += time.perf_counter() - start

        stego = output["stego"]
        recovered = decoder_to_rgb(output["recovered_secret"])
        b, _, height, width = cover.shape
        metrics = {
            "stego_psnr_clean": float(psnr(stego, cover).item()),
            "stego_ssim_clean": float(ssim(stego, cover).item()),
            **{
                f"secret_{name}_clean": value
                for name, value in _recovery_metrics(recovered, secret).items()
            },
            "bpp_raw_rgb_payload": (
                secret.shape[1] * secret.shape[2] * secret.shape[3] * 8
                / (height * width)
            ),
        }

        for attack_name, attack_fn in attack_functions.items():
            attacked_stego = attack_fn(stego)
            attacked_recovery = decoder_to_rgb(model.decoder(attacked_stego))
            metrics.update({
                f"secret_{name}_{attack_name}": value
                for name, value in _recovery_metrics(
                    attacked_recovery, secret
                ).items()
            })

        for key, value in metrics.items():
            if not torch.isfinite(torch.tensor(value)):
                continue
            totals[key] = totals.get(key, 0.0) + value * b
        sample_count += b

    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty test dataset.")

    results = {
        key: value / sample_count
        for key, value in totals.items()
    }
    results["clean_inference_seconds"] = inference_seconds
    results["clean_inference_seconds_per_sample"] = inference_seconds / sample_count
    results["trainable_parameters"] = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    project_root = Path(config.get("project_root", Path(__file__).resolve().parents[1]))
    metrics_dir = project_root / config.get("output", {}).get(
        "metrics_dir", "results_cnn/metrics"
    )
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "evaluation_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=2)
    return results
