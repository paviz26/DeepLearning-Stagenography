import csv, random
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_from_config(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def dtype_from_config(name):
    name = name.lower()
    if name in ("float32", "fp32", "bfloat32"):
        if name == "bfloat32":
            print("PyTorch has no bfloat32 dtype; using float32 as the requested full-precision mode.")
        return torch.float32
    if name in ("float16", "fp16"):
        return torch.float16
    if name in ("bfloat16", "bf16"):
        return torch.bfloat16
    raise ValueError(f"Unsupported precision: {name}")


def save_tensor_image(x, path):
    x = x.detach().float().cpu().clamp(0, 1)
    arr = (x.permute(1,2,0).numpy() * 255).round().astype("uint8")
    Image.fromarray(arr).save(path)


def save_sample_comparison(cover, secret, stego, recovered, path):
    images = []
    for tensor in (cover, secret, stego, recovered):
        tensor = tensor.detach().float().cpu().clamp(0, 1)
        arr = (tensor.permute(1, 2, 0).numpy() * 255).round().astype("uint8")
        images.append(Image.fromarray(arr))

    labels = ("Original Image", "Secret Image", "Stego Image", "Recovered Secret")
    width, height = images[0].size
    label_height = 24
    comparison = Image.new("RGB", (width * len(images), height + label_height), "white")
    draw = ImageDraw.Draw(comparison)
    font = ImageFont.load_default()

    for index, (image, label) in enumerate(zip(images, labels)):
        if image.size != (width, height):
            image = image.resize((width, height))
        x = index * width
        comparison.paste(image, (x, 0))
        text_width = draw.textbbox((0, 0), label, font=font)[2]
        draw.text((x + (width - text_width) // 2, height + 5), label,
                  fill="black", font=font)

    comparison.save(path)


def append_metrics(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow({k: (v.item() if hasattr(v, "item") else v) for k,v in row.items()})


def plot_csv(csv_path, output_dir):
    import pandas as pd
    path = Path(csv_path)
    if not path.exists():
        return
    df = pd.read_csv(path)
    if "epoch" not in df:
        return
    for col in df.columns:
        if col in ("epoch", "lr"):
            continue
        plt.figure(figsize=(8,4))
        plt.plot(df["epoch"], df[col])
        plt.xlabel("Epoch")
        plt.ylabel(col)
        plt.grid(alpha=.25)
        plt.tight_layout()
        plt.savefig(Path(output_dir) / f"{col}.png", dpi=140)
        plt.close()


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def prune_checkpoints(folder, keep):
    paths = sorted(Path(folder).glob("epoch_*.pt"), key=lambda p: p.stat().st_mtime)
    if keep > 0:
        for p in paths[:-keep]:
            p.unlink(missing_ok=True)
