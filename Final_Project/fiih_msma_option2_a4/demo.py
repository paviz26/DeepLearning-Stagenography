"""Hide one secret image in one cover image and recover it.

    python demo.py --ckpt runs/mixed/best.pt --cover cover.png --secret secret.png --out demo_out

Saves the stego both losslessly (float32 .npy) and as an 8-bit PNG so you can see how much the
8-bit rounding hurts: the hidden residual is tiny, and a PNG/JPEG on disk quantises it.
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

from metrics import psnr
from model import FIIH
from viz import save_panel


def load(path, size):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


def save(t, path):
    arr = (t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cover", required=True)
    ap.add_argument("--secret", required=True)
    ap.add_argument("--size", type=int, default=128, help="must match the size used in training")
    ap.add_argument("--out", default="demo_out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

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

    cover, secret = load(args.cover, args.size).to(device), load(args.secret, args.size).to(device)
    stego = model.make_stego(cover, model.hide(secret))
    rec_float = model.reveal(model.residual(cover, stego))
    stego_q = (stego.clamp(0, 1) * 255).round() / 255
    rec_q = model.reveal(model.residual(cover, stego_q))

    np.save(os.path.join(args.out, "stego_float32.npy"), stego.cpu().numpy())
    save(stego, os.path.join(args.out, "stego_uint8.png"))
    save(rec_float, os.path.join(args.out, "recovered_from_float.png"))
    save(rec_q, os.path.join(args.out, "recovered_from_uint8.png"))
    save_panel(os.path.join(args.out, "panel.png"), cover, secret, stego, rec_float, n=1)
    print(f"saved {os.path.join(args.out, 'panel.png')} (cover | secret | stego | recovered | residual)")
    print(f"cover vs stego         : {psnr(stego, cover).item():.2f} dB")
    print(f"secret vs recovered    : {psnr(rec_float, secret).item():.2f} dB  (lossless float stego)")
    print(f"secret vs recovered    : {psnr(rec_q, secret).item():.2f} dB  (stego saved as 8-bit PNG)")


if __name__ == "__main__":
    main()