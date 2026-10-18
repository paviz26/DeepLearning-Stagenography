"""Report DenseJIN parameters and estimated forward/backward FLOPs.

Example:
    python profile.py results/checkpoints/epoch_00001.pth
    python profile.py checkpoint.pth --patch-size 256 --batch-size 2 --device cuda


    Run:
    python "Assignment 3/densejin/profile.py" "/run/media/ankur/Data/Ankur/Github/DeepLearning-Stagenography/Assignment 3/densejin/results/checkpoints/epoch_00159.pth"
"""

import argparse
from pathlib import Path

# This file is named ``profile.py``. cProfile imports the standard-library
# module under that name and reads these docstrings while PyTorch initializes.
# Provide compatible entry points before importing torch to avoid the local
# script shadowing the standard library module.
def run(statement, filename=None, sort=-1):
    """Run a statement under the cProfile profiler."""
    import cProfile
    return cProfile.run(statement, filename, sort)


def runctx(statement, globals_, locals_, filename=None, sort=-1):
    """Run a statement under cProfile with explicit globals and locals."""
    import cProfile
    return cProfile.runctx(statement, globals_, locals_, filename, sort)


import torch
from torch.utils.flop_counter import FlopCounterMode

from model import DenseJIN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", help="Optional .pt/.pth DenseJIN checkpoint")
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.patch_size <= 0 or args.batch_size <= 0:
        parser.error("patch-size and batch-size must be positive")

    device = torch.device(args.device)
    model = DenseJIN()
    if args.checkpoint:
        path = Path(args.checkpoint)
        if not path.is_file():
            parser.error(f"checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict):
            # Use saved architecture values when present, then load its weights.
            config = checkpoint.get("config", {})
            architecture = {
                "image_channels": "channels",
                "num_invertible_blocks": "num_invertible_blocks",
                "growth_rate": "dense_growth_rate",
                "num_layers": "dense_num_layers",
                "clamp": "clamp",
            }
            kwargs = {arg: config[key] for arg, key in architecture.items() if key in config}
            if kwargs:
                model = DenseJIN(**kwargs)
            state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        else:
            parser.error("expected a checkpoint dictionary containing model_state_dict")
        model.load_state_dict(state)

    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    x_cov = torch.randn(args.batch_size, model.image_channels, args.patch_size, args.patch_size, device=device)
    x_sec = torch.randn_like(x_cov)
    with torch.no_grad(), FlopCounterMode(display=False) as forward_counter:
        model(x_cov, x_sec)
    forward_flops = forward_counter.get_total_flops()

    model.train()
    model.zero_grad(set_to_none=True)
    x_cov = x_cov.detach().requires_grad_(True)
    x_sec = x_sec.detach().requires_grad_(True)
    with FlopCounterMode(display=False) as train_counter:
        outputs = model(x_cov, x_sec)
        sum(t.float().sum() for t in outputs if torch.is_tensor(t)).backward()
    backward_flops = max(0, train_counter.get_total_flops() - forward_flops)

    print(f"Checkpoint: {args.checkpoint or 'none (default DenseJIN weights)'}")
    print(f"Input: batch={args.batch_size}, shape={tuple(x_cov.shape)}; full embed + extract")
    print(f"Total parameters: {n_params:,}")
    print(f"Forward: {forward_flops / 1e9:.6f} GFLOPs")
    print(f"Backward: {backward_flops / 1e9:.6f} GFLOPs")
    print("FLOPs are estimates for this input size and supported PyTorch operations.")


if __name__ == "__main__":
    main()
