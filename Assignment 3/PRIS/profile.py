"""Report PRIS parameters and estimated forward/backward FLOPs.

PRIS expects two Haar-DWT transformed RGB images concatenated along channels.
``--patch-size`` is the original image resolution; the profiled tensor has
24 channels and half that spatial resolution. Example:
    python profile.py path/to/checkpoint.pth --patch-size 224



    Run:
    python "Assignment 3/PRIS/profile.py" "Assignment 3/PRIS/results/checkpoints/model_checkpoint_00005.pt" --patch-size 224
"""

import argparse
from pathlib import Path

# cProfile imports the standard-library module as ``profile``. Since this
# script has that filename, expose its documented entry points before torch
# imports cProfile during initialization.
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

from model import PRIS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", help="Optional .pt/.pth PRIS checkpoint")
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.patch_size <= 0 or args.batch_size <= 0 or args.patch_size % 2:
        parser.error("patch-size must be a positive even number and batch-size must be positive")

    device = torch.device(args.device)
    model = PRIS()
    if args.checkpoint:
        path = Path(args.checkpoint)
        if not path.is_file():
            parser.error(f"checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict) and "net" in checkpoint:
            state = checkpoint["net"]
            state = {k: v for k, v in state.items() if "tmp_var" not in k}
        elif isinstance(checkpoint, dict):
            state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        else:
            parser.error("expected a checkpoint dictionary containing 'net' or a state_dict")
        model.load_state_dict(state)

    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    dwt_size = args.patch_size // 2
    x = torch.randn(args.batch_size, 24, dwt_size, dwt_size, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as forward_counter:
        model(x)
    forward_flops = forward_counter.get_total_flops()

    model.train()
    model.zero_grad(set_to_none=True)
    x = x.detach().requires_grad_(True)
    with FlopCounterMode(display=False) as train_counter:
        model(x).float().sum().backward()
    backward_flops = max(0, train_counter.get_total_flops() - forward_flops)

    print(f"Checkpoint: {args.checkpoint or 'none (default PRIS weights)'}")
    print(f"Input: batch={args.batch_size}, DWT shape={tuple(x.shape)}; cover + secret concatenated")
    print(f"Total parameters: {n_params:,}")
    print(f"Forward: {forward_flops / 1e9:.6f} GFLOPs")
    print(f"Backward: {backward_flops / 1e9:.6f} GFLOPs")
    print("FLOPs are estimates for this input size and supported PyTorch operations.")


if __name__ == "__main__":
    main()
