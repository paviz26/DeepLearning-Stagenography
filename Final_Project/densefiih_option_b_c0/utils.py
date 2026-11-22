import csv, random, shutil
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(value):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() is False. "
            "Check the NVIDIA driver and install a CUDA-enabled PyTorch build."
        )
    return device


def resolve_dtype(name):
    name = str(name).lower()
    if name in ("float32", "fp32", "bfloat32"):
        # PyTorch has no bfloat32 dtype; treat this explicit alias as float32.
        return torch.float32
    if name in ("float16", "fp16"):
        return torch.float16
    if name in ("bfloat16", "bf16"):
        return torch.bfloat16
    raise ValueError(f"Unsupported precision '{name}'")


def save_image_tensor(tensor, path):
    x = tensor.detach().float().cpu().clamp(0, 1)
    arr = (x.permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    Image.fromarray(arr).save(path)


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow({k: float(v) if hasattr(v, "item") else v for k, v in row.items()})


def plot_metrics(csv_path, output_path):
    import pandas as pd
    p = Path(csv_path)
    if not p.exists():
        return
    df = pd.read_csv(p)
    if "epoch" not in df or len(df) < 1:
        return
    for col in [c for c in df.columns if c not in ("epoch", "lr")]:
        plt.figure(figsize=(8, 4))
        plt.plot(df["epoch"], df[col], label=col)
        plt.xlabel("Epoch")
        plt.ylabel(col)
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(output_path) / f"{col}.png", dpi=140)
        plt.close()


def prune_checkpoints(directory, keep):
    files = sorted(Path(directory).glob("epoch_*.pt"), key=lambda p: p.stat().st_mtime)
    for p in files[:-keep] if keep > 0 else []:
        p.unlink(missing_ok=True)
