"""Params and GFLOPs of every experiment variant (for the comparison tables in the report).

    python profile_models.py                 # 12 blocks, 128x128, the A1/A10/B1/D1 variants
    python profile_models.py --blocks 16 --size 224

GFLOPs are for ONE image pair through hide + reveal (forward). Backward is about 2x forward,
so forward + backward is about 3x the number printed.
"""
import argparse

import torch
from torch.utils.flop_counter import FlopCounterMode

from model import FIIH

VARIANTS = [
    ("A0 baseline", {}),
    ("A1 CBAM", {"attn": "cbam"}),
    ("A10 Triplet", {"attn": "triplet"}),
    ("B1 Swin", {"swin": True}),
    ("D1 PRIS enhance", {"enhance": True}),
]


def profile(blocks, size, **kw):
    m = FIIH(blocks, **kw).eval()
    params = sum(p.numel() for p in m.parameters())
    cover, secret = torch.rand(1, 3, size, size), torch.rand(1, 3, size, size)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(cover, secret)
    return params, fc.get_total_flops() / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--size", type=int, default=128)
    args = ap.parse_args()
    print(f"{'variant':<18}{'params (M)':>11}{'GFLOPs fwd':>12}{'GFLOPs fwd+bwd':>16}")
    for name, kw in VARIANTS:
        p, g = profile(args.blocks, args.size, **kw)
        print(f"{name:<18}{p / 1e6:11.3f}{g:12.2f}{3 * g:16.2f}")


if __name__ == "__main__":
    main()
