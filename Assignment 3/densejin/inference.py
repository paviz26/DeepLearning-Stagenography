"""
inference.py
=============
Load a saved checkpoint (results/checkpoints/epoch_XXXXX.pth) and run
DenseJIN on a cover/secret image pair, saving the stego image and the
recovered secret image to disk.

Usage:
    python inference.py --checkpoint results/checkpoints/epoch_00099.pth \
        --cover path/to/cover.png --secret path/to/secret.png \
        --out_dir ./inference_out
"""

import argparse
import os

import torch
import numpy as np
from PIL import Image

from config import get_config
from model import DenseJIN
from distortions import DistortionPipeline
import utils


def load_image(path, patch_size=None, device="cpu"):
    img = Image.open(path).convert("RGB")
    if patch_size is not None:
        img = img.resize((patch_size, patch_size), Image.BICUBIC)
    arr = np.array(img, dtype=np.uint8)
    t = torch.from_numpy(arr).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return t.to(device)


def save_image(t: torch.Tensor, path: str):
    arr = (t.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cover", required=True)
    p.add_argument("--secret", required=True)
    p.add_argument("--out_dir", default="./inference_out")
    p.add_argument("--patch_size", type=int, default=None,
                    help="Resize both images to this size (square). "
                         "If omitted, the images must already share the "
                         "same H,W and be even-sized (DWT requirement).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no_distortion", action="store_true",
                   help="Extract from the clean stego image")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = get_config()

    model = DenseJIN(
        image_channels=cfg.channels,
        num_invertible_blocks=cfg.num_invertible_blocks,
        growth_rate=cfg.dense_growth_rate,
        num_layers=cfg.dense_num_layers,
        clamp=cfg.clamp,
    ).to(args.device)

    epoch, it = utils.load_checkpoint(
        args.checkpoint, model, map_location=args.device,
        expected_architecture_version=cfg.architecture_version)
    print(f"Loaded checkpoint from epoch {epoch} (iter {it})")
    model.eval()

    cover = load_image(args.cover, args.patch_size, args.device)
    secret = load_image(args.secret, args.patch_size, args.device)
    distortion = (DistortionPipeline(cfg.attack_config_dict())
                  if cfg.use_distortion_pipeline and not args.no_distortion
                  else None)

    with torch.no_grad():
        stego, _ = model.embed(cover, secret)
        received = distortion.apply(stego) if distortion is not None else stego
        _, secret_rec = model.extract(received)

    save_image(stego, os.path.join(args.out_dir, "stego.png"))
    save_image(secret_rec, os.path.join(args.out_dir, "recovered_secret.png"))
    print(f"Saved stego.png and recovered_secret.png to {args.out_dir}")


if __name__ == "__main__":
    main()
