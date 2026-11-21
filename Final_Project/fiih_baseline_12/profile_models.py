"""Params and GFLOPs of every experiment variant (for the comparison tables in the report).
The variant list, depth, crop size and multipliers are all in config.yaml (profiling).

    python profile_models.py
    python profile_models.py --blocks 16 --size 224

GFLOPs are for ONE image pair through hide + reveal (forward).
"""
import argparse

import torch
from torch.utils.flop_counter import FlopCounterMode

from config import config_from_args, get_config
from model import FIIH


def profile(blocks, size, attn=None, swin=None, enhance=None):
    cfg = get_config()
    m = FIIH(blocks, attn=attn, swin=swin, enhance=enhance).eval()
    params = sum(p.numel() for p in m.parameters())
    b = cfg.profiling.batch_size
    cover, secret = torch.rand(b, 3, size, size), torch.rand(b, 3, size, size)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(cover, secret)
    return params, fc.get_total_flops() / cfg.profiling.billion


def main():
    ap = argparse.ArgumentParser(description="Profile FIIH variants (defaults from config.yaml)")
    cfg = config_from_args(ap)
    prof = cfg.profiling
    ap.add_argument("--blocks", type=int, default=prof.blocks)
    ap.add_argument("--size", type=int, default=prof.size)
    args = ap.parse_args()
    print(f"{'variant':<18}{'params (M)':>11}{'GFLOPs fwd':>12}{'GFLOPs fwd+bwd':>16}")
    for v in prof.variants:
        p, g = profile(args.blocks, args.size, v.attn, v.swin, v.enhance)
        print(f"{v.name:<18}{p / prof.million:11.3f}{g:12.2f}"
              f"{prof.backward_multiplier * g:16.2f}")


if __name__ == "__main__":
    main()
