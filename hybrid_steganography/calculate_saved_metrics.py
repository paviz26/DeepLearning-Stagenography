"""Calculate pixel classification metrics from saved test images."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_ROOT = PROJECT_ROOT / "results" / "images"
OUTPUT_PATH = PROJECT_ROOT / "results" / "metrics" / "saved_image_classification_metrics.json"
THRESHOLD = 0.5


def load_mask(path):
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return image >= THRESHOLD


def calculate(target, prediction):
    true_positive = np.logical_and(prediction, target).sum()
    true_negative = np.logical_and(~prediction, ~target).sum()
    false_positive = np.logical_and(prediction, ~target).sum()
    false_negative = np.logical_and(~prediction, target).sum()

    total = true_positive + true_negative + false_positive + false_negative
    accuracy = (true_positive + true_negative) / max(total, 1)
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1_score = (2 * precision * recall / (precision + recall)
                if precision + recall else 0.0)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
    }


def main():
    secret_dir = IMAGE_ROOT / "secret"
    recovered_dir = IMAGE_ROOT / "recovered"
    secret_files = sorted(secret_dir.glob("test_*.png"))

    if not secret_files:
        raise FileNotFoundError(f"No saved secret images found in {secret_dir}")

    case_results = {}
    for secret_path in secret_files:
        recovered_path = recovered_dir / secret_path.name
        if not recovered_path.exists():
            raise FileNotFoundError(f"Missing recovered image: {recovered_path}")
        case_results[secret_path.stem] = calculate(
            load_mask(secret_path),
            load_mask(recovered_path),
        )

    aggregate = {
        key: float(np.mean([result[key] for result in case_results.values()]))
        for key in ("accuracy", "precision", "recall", "f1_score")
    }
    output = {
        "description": "Pixel-level binary metrics from saved clean secret/recovery images",
        "threshold": THRESHOLD,
        "test_cases": len(case_results),
        "aggregate": aggregate,
        "cases": case_results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))
    print(f"Saved {len(case_results)} case results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
