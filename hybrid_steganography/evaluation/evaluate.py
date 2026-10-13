"""
Evaluation stage for the hybrid steganography pipeline.

Why this stage matters:
    - the model can look good during training, but the real question is
      whether it still hides information well on unseen test images;
    - this function checks both clean-image quality and robustness under
      attack, so the final numbers reflect true end-to-end performance.
"""

import json
from pathlib import Path

import torch

from attacks.distortions import DistortionPipeline
from metrics.image_metrics import compute_metrics


@torch.no_grad()
def evaluate(
    model,
    test_loader,
    config,
    device
):
    """
    Run one full evaluation pass over the test set.

    The evaluator answers three questions:
        1. Is the generated stego image visually close to the cover?
        2. Can the decoder recover the secret accurately?
        3. Can the secret still be recovered after image distortions?
    """

    model.eval()

    attacks = DistortionPipeline(config)

    totals = {}
    batches = 0

    for batch in test_loader:
        cover = batch["cover"].to(device)
        secret = batch["secret"].to(device)

        output = model(cover, secret)
        stego = output["stego"]
        recovered_secret = output["recovered_secret"]

        attacked_stego = attacks.apply(stego)
        robust_output = model(cover, secret, attacked_stego=attacked_stego)
        robust_recovered_secret = robust_output["recovered_secret"]

        metrics = compute_metrics(
            cover=cover,
            stego=stego,
            secret=secret,
            recovered_secret=recovered_secret,
            robust_recovered_secret=robust_recovered_secret,
        )

        for key, value in metrics.items():
            if value == float("inf"):
                continue
            totals[key] = totals.get(key, 0.0) + value

        batches += 1

    results = {}
    for key, value in totals.items():
        results[key] = value / batches

    metrics_dir = (
        Path(config.get("project_root", Path(__file__).resolve().parents[1]))
        / config.get("output", {}).get("metrics_dir", "results/metrics")
    )
    metrics_dir.mkdir(parents=True, exist_ok=True)

    with open(
        metrics_dir / "evaluation_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=2)

    return results
