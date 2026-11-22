"""Evaluate a checkpoint on a folder (e.g. DIV2K_valid_HR): cover/stego and secret/recovery
PSNR + SSIM under clean, 8-bit quantisation, Gaussian noise, dropout (with field filling) and
real JPEG -- the same grid as paper Tables I-IV.

    python evaluate.py --ckpt runs/mixed/best.pt --data-dir DIV2K_valid_HR --out results.csv
"""
import argparse
import csv
import os

import torch

from data import load_all
from distortions import transmit, apply_extended_attack
from metrics import psnr, ssim
from model import FIIH
from plots import plot_attacks
from viz import save_panel

GRID = ([("clean", None), ("clean_uint8", None)]
        + [("gaussian", s) for s in (10, 20, 30)]
        + [("dropout", r) for r in (0.1, 0.3, 0.5, 0.7, 0.9)]
        + [("jpeg", q) for q in (20, 40, 80)]
        + [("resize", s) for s in (0.5, 0.8, 0.95)]
        + [("crop", s) for s in (0.7, 0.85, 0.95)]
        + [("blur", s) for s in (0.5, 1.0, 1.5)]
        + [("brightness", s) for s in (-0.15, 0.15)]
        + [("contrast", s) for s in (0.8, 1.2)]
        + [("saturation", s) for s in (0.7, 1.3)])


@torch.no_grad()
def panel(model, x, device, name, strength, path, n=4, fill_iters=1, seed=0, field_size=None):
    torch.manual_seed(seed)
    cover, secret = x[:n].to(device), x.roll(1, 0)[:n].to(device)
    stego = model.make_stego(cover, model.hide(secret))
    if name == "clean_uint8":
        stego = (stego.clamp(0, 1) * 255).round() / 255
    att, mask = apply_extended_attack(stego, None if name.startswith("clean") else name, strength, jpeg_mode="real")
    fill_field_size = field_size if name == "dropout" else None
    rec = model.reveal(model.receive_residual(cover, att, mask, fill_iters, fill_field_size))
    label = "Recovered" if name.startswith("clean") else f"Recovered ({name} {strength})"
    save_panel(path, cover, secret, stego, rec, n=n, rec_label=label)


@torch.no_grad()
def run(model, x, device, name, strength, bs=8, fill_iters=1, seed=0, field_size=None):
    torch.manual_seed(seed)
    cover_all, secret_all = x, x.roll(1, 0)
    acc = {k: [] for k in ("ps", "ss", "pr", "sr")}
    for i in range(0, len(x), bs):
        cover, secret = cover_all[i:i + bs].to(device), secret_all[i:i + bs].to(device)
        stego = model.make_stego(cover, model.hide(secret))
        if name == "clean_uint8":  # what you get if the stego is saved as an 8-bit PNG
            stego = (stego.clamp(0, 1) * 255).round() / 255
        attack = None if name.startswith("clean") else name
        att, mask = apply_extended_attack(stego, attack, strength, jpeg_mode="real")
        fill_field_size = field_size if name == "dropout" else None
        rec = model.reveal(model.receive_residual(cover, att, mask, fill_iters, fill_field_size))
        acc["ps"].append(psnr(stego, cover))
        acc["ss"].append(ssim(stego.clamp(0, 1), cover, False))
        acc["pr"].append(psnr(rec, secret))
        acc["sr"].append(ssim(rec.clamp(0, 1), secret, False))
    return {k: torch.cat(v).mean().item() for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--crop", type=int, default=128, help="must match the size used in training")
    ap.add_argument("--n", type=int, default=0, help="limit number of images (0 = all)")
    ap.add_argument("--fill-iters", type=int, default=1)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--viz-dir", default="eval_panels", help="folder for one picture per attack ('' = off)")
    ap.add_argument("--viz-n", type=int, default=4, help="image pairs per picture")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    if "config" in ck:
        mc = ck["config"]["model"]
        model = FIIH(
            n_blocks=mc["blocks"], clamp=mc["clamp"], sign=mc["sign"],
            msma=mc["msma"]["enabled"], msma_reduction=mc["msma"]["reduction"],
            shuffle_groups=mc["msma"]["shuffle_groups"],
            spatial_kernels=tuple(mc["msma"]["spatial_kernels"]),
            receiver_enhancement=mc["receiver_enhancement"]["enabled"],
            enhancer_width=mc["receiver_enhancement"]["width"],
            enhancer_depth=mc["receiver_enhancement"]["depth"]).to(device).eval()
    else:
        a = ck.get("args", {})
        model = FIIH(a.get("blocks", 16), clamp=a.get("clamp", 2.0), sign=a.get("sign", "minus"),
                      msma=False, receiver_enhancement=False).to(device).eval()
    model.load_state_dict(ck["model"])
    field_size = ck.get("config", {}).get("distortion", {}).get("dropout", {}).get("field_size")
    x = load_all(args.data_dir, args.crop, args.n or None)
    print(f"{len(x)} image pairs (secret = next image, wrapping)\n")
    print(f"{'attack':<12}{'strength':<9}{'PSNR c/s':>9}{'SSIM c/s':>9}{'PSNR s/r':>9}{'SSIM s/r':>9}")
    rows = []
    for name, s in GRID:
        r = run(model, x, device, name, s, fill_iters=args.fill_iters, field_size=field_size)
        rows.append((name, s, r["ps"], r["ss"], r["pr"], r["sr"]))
        if args.viz_dir:
            os.makedirs(args.viz_dir, exist_ok=True)
            panel(model, x, device, name, s, os.path.join(args.viz_dir, f"{name}_{s}.png"),
                  args.viz_n, args.fill_iters, field_size=field_size)
        print(f"{name:<12}{str(s):<9}{r['ps']:9.2f}{r['ss']:9.4f}{r['pr']:9.2f}{r['sr']:9.4f}")
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attack", "strength", "psnr_cover_stego", "ssim_cover_stego",
                    "psnr_secret_recovered", "ssim_secret_recovered"])
        w.writerows(rows)
    out_dir = os.path.join(os.path.dirname(args.out) or ".", "result_plots")
    plot_attacks(args.out, out_dir)
    print(f"\nsaved {args.out} and the charts in {out_dir}")


if __name__ == "__main__":
    main()