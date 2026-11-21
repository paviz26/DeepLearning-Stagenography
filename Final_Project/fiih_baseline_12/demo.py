"""Hide one secret image in one cover image and recover it.

    python demo.py --ckpt runs/mixed/best.pt --cover cover.png --secret secret.png

Saves the stego both losslessly (float32 .npy) and as an 8-bit PNG so you can see how much the
8-bit rounding hurts. All paths/output names come from config.yaml.
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

from config import config_from_args, get_config, require, resolve_device
from metrics import psnr
from model import build_model
from viz import save_panel


def load(path, size):
    cfg = get_config()
    resample = getattr(Image, str(cfg.data.resize_mode).upper(), Image.BICUBIC)
    img = Image.open(path).convert("RGB").resize((size, size), resample)
    arr = np.asarray(img, dtype=np.float32) / cfg.data.normalization_scale
    return torch.from_numpy(arr).permute(2, 0, 1)[None]


def save(t, path):
    cfg = get_config()
    lo, hi = cfg.metrics.psnr.clamp_min, cfg.metrics.psnr.clamp_max
    arr = (t[0].clamp(lo, hi).permute(1, 2, 0).cpu().numpy() * cfg.data.normalization_scale)
    Image.fromarray(arr.round().astype(np.uint8)).save(path)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Demo FIIH (defaults from config.yaml)")
    cfg = config_from_args(ap)
    p = cfg.paths
    ap.add_argument("--ckpt", default=p.checkpoint)
    ap.add_argument("--cover", default=p.cover_image)
    ap.add_argument("--secret", default=p.secret_image)
    ap.add_argument("--size", type=int, default=cfg.data.crop_size, help="must match training")
    ap.add_argument("--out", default=p.demo_dir)
    args = ap.parse_args()
    for flag, value in (("--ckpt", args.ckpt), ("--cover", args.cover), ("--secret", args.secret)):
        require(cfg, value, flag, ap)
    os.makedirs(args.out, exist_ok=True)

    device = resolve_device()
    ck = torch.load(args.ckpt, map_location=device)
    model = build_model(ck["args"]).to(device).eval()
    model.load_state_dict(ck["model"])

    cover, secret = load(args.cover, args.size).to(device), load(args.secret, args.size).to(device)
    stego = model.make_stego(cover, model.hide(secret))
    rec_float = model.reveal(model.residual(cover, stego))
    names = p.filenames
    if cfg.demo.quantize_uint8:
        scale = cfg.data.normalization_scale
        stego_q = (stego.clamp(0, 1) * scale).round() / scale
        rec_q = model.reveal(model.residual(cover, stego_q))

    np.save(os.path.join(args.out, names.demo_stego_float), stego.cpu().numpy())
    save(stego, os.path.join(args.out, names.demo_stego_uint8))
    save(rec_float, os.path.join(args.out, names.demo_recovered_float))
    if cfg.demo.quantize_uint8:
        save(rec_q, os.path.join(args.out, names.demo_recovered_uint8))
    panel_path = os.path.join(args.out, names.demo_panel)
    save_panel(panel_path, cover, secret, stego, rec_float, n=cfg.demo.panel_count)
    print(f"saved {panel_path} (cover | secret | stego | recovered | residual)")
    print(f"cover vs stego         : {psnr(stego, cover).item():.2f} dB")
    print(f"secret vs recovered    : {psnr(rec_float, secret).item():.2f} dB  (lossless float stego)")
    if cfg.demo.quantize_uint8:
        print(f"secret vs recovered    : {psnr(rec_q, secret).item():.2f} dB  (stego saved as 8-bit PNG)")


if __name__ == "__main__":
    main()
