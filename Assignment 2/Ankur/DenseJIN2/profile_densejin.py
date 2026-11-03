"""
profile_densejin.py
===================
Profiler script for DenseJIN current implementation.
Calculates and reports:
1. Number of GFLOPS required for forward pass (Embedding, Extraction, Full Round-Trip, Submodules)
2. Number of GFLOPS required for backward pass (Loss backpropagation & autograd gradient calculation)
3. Number of parameters learned (Trainable/learned vs Total, Submodule hierarchy, Memory size)

Usage:
    python profile_densejin.py
    python profile_densejin.py --checkpoint results/checkpoints/epoch_00321.pth
    python profile_densejin.py --patch_size 128 --batch_size 1 --device cuda --save_report densejin_profile_report.txt
"""

import argparse
import os
import sys
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from config import get_config
from model import DenseJIN
from losses import DenseJINLoss
import utils


def count_parameters(model: nn.Module):
    """
    Returns total parameters, trainable/learned parameters, and hierarchical breakdown.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    # Submodule breakdown
    submodules = {}

    # NIUM
    nium_total = sum(p.numel() for p in model.nium.parameters())
    nium_trainable = sum(p.numel() for p in model.nium.parameters() if p.requires_grad)
    submodules["NIUM (Noninvertible U-Net)"] = {
        "total": nium_total,
        "trainable": nium_trainable,
    }

    # DIM total
    dim_total = sum(p.numel() for p in model.dim.parameters())
    dim_trainable = sum(p.numel() for p in model.dim.parameters() if p.requires_grad)
    
    # DIM - Invertible Blocks
    blocks_total = sum(p.numel() for p in model.dim.blocks.parameters())
    blocks_trainable = sum(p.numel() for p in model.dim.blocks.parameters() if p.requires_grad)

    # DIM - CSM
    csm_total = sum(p.numel() for p in model.dim.csm.parameters())
    csm_trainable = sum(p.numel() for p in model.dim.csm.parameters() if p.requires_grad)

    submodules["DIM (Dense Invertible Module - Total)"] = {
        "total": dim_total,
        "trainable": dim_trainable,
    }
    submodules["  └─ Invertible Blocks (8 Blocks)"] = {
        "total": blocks_total,
        "trainable": blocks_trainable,
    }

    # Breakdown per Invertible Block
    for i, block in enumerate(model.dim.blocks):
        blk_total = sum(p.numel() for p in block.parameters())
        blk_trainable = sum(p.numel() for p in block.parameters() if p.requires_grad)
        submodules[f"      └─ Block {i+1}"] = {
            "total": blk_total,
            "trainable": blk_trainable,
        }

    submodules["  └─ CSM (Channel Squeeze Module)"] = {
        "total": csm_total,
        "trainable": csm_trainable,
    }

    # DWT / IDWT
    dwt_params = sum(p.numel() for p in model.dwt.parameters())
    idwt_params = sum(p.numel() for p in model.idwt.parameters())
    submodules["Haar DWT & IDWT (Wavelet)"] = {
        "total": dwt_params + idwt_params,
        "trainable": 0,
    }

    return {
        "total": total_params,
        "trainable": trainable_params,
        "non_trainable": non_trainable_params,
        "param_bytes_fp32": total_params * 4,
        "param_bytes_fp16": total_params * 2,
        "submodules": submodules,
    }


def measure_flops(model: DenseJIN, criterion: DenseJINLoss, patch_size: int = 128,
                  batch_size: int = 1, device: str = "cpu"):
    """
    Measures forward and backward FLOPs using PyTorch FlopCounterMode.
    """
    model.to(device)
    model.eval()

    # Input tensors
    x_cov = torch.randn(batch_size, model.image_channels, patch_size, patch_size, device=device)
    x_sec = torch.randn(batch_size, model.image_channels, patch_size, patch_size, device=device)

    # 1. Embedding Forward Pass
    with FlopCounterMode(display=False) as fwd_emb_counter:
        x_ste, r = model.embed(x_cov, x_sec)
    fwd_emb_flops = fwd_emb_counter.get_total_flops()

    # 2. Extraction Forward Pass
    with FlopCounterMode(display=False) as fwd_ext_counter:
        x_cov_rec, x_sec_rec = model.extract(x_ste)
    fwd_ext_flops = fwd_ext_counter.get_total_flops()

    # 3. Full Round-Trip Forward Pass (embed + extract)
    with FlopCounterMode(display=False) as fwd_full_counter:
        x_ste_full, r_full = model.embed(x_cov, x_sec)
        x_cov_rec_full, x_sec_rec_full = model.extract(x_ste_full)
    fwd_full_flops = fwd_full_counter.get_total_flops()

    # 4. Backward Pass (Training Loss Backpropagation)
    # Enable gradients for parameters
    model.train()
    x_cov_train = torch.randn(batch_size, model.image_channels, patch_size, patch_size, device=device)
    x_sec_train = torch.randn(batch_size, model.image_channels, patch_size, patch_size, device=device)
    model.zero_grad()

    x_ste_tr, r_tr = model.embed(x_cov_train, x_sec_train)
    x_cov_rec_tr, x_sec_rec_tr = model.extract(x_ste_tr)
    loss, _ = criterion(x_cov_train, x_ste_tr, x_sec_train, x_sec_rec_tr)

    with FlopCounterMode(display=False) as bwd_loss_counter:
        loss.backward()
    bwd_loss_flops = bwd_loss_counter.get_total_flops()

    # 5. Backward Pass (Autograd Full Graph with Input Gradients)
    model.zero_grad()
    x_cov_grad = torch.randn(batch_size, model.image_channels, patch_size, patch_size, device=device, requires_grad=True)
    x_sec_grad = torch.randn(batch_size, model.image_channels, patch_size, patch_size, device=device, requires_grad=True)

    x_ste_g, r_g = model.embed(x_cov_grad, x_sec_grad)
    x_cov_rec_g, x_sec_rec_g = model.extract(x_ste_g)
    loss_g, _ = criterion(x_cov_grad, x_ste_g, x_sec_grad, x_sec_rec_g)

    with FlopCounterMode(display=False) as bwd_full_counter:
        loss_g.backward()
    bwd_full_flops = bwd_full_counter.get_total_flops()

    # Submodule Forward FLOPs Breakdown
    # NIUM
    X_cov_dwt = model.dwt(x_cov)
    X_sec_dwt = model.dwt(x_sec)
    with FlopCounterMode(display=False) as nium_counter:
        X_nium = model.nium(X_cov_dwt, X_sec_dwt)
    nium_flops = nium_counter.get_total_flops()

    # DIM
    with FlopCounterMode(display=False) as dim_counter:
        X_ste_dwt, R_dwt = model.dim(X_cov_dwt, X_sec_dwt, X_nium)
    dim_flops = dim_counter.get_total_flops()

    return {
        "fwd_emb_flops": fwd_emb_flops,
        "fwd_ext_flops": fwd_ext_flops,
        "fwd_full_flops": fwd_full_flops,
        "bwd_loss_flops": bwd_loss_flops,
        "bwd_full_flops": bwd_full_flops,
        "nium_flops": nium_flops,
        "dim_flops": dim_flops,
    }


def generate_report(checkpoint_path: str, epoch: int, global_iter: int,
                    param_stats: dict, flop_stats: dict, patch_size: int,
                    batch_size: int, device: str) -> str:
    lines = []
    lines.append("=" * 80)
    lines.append("                DENSEJIN MODEL PROFILING REPORT")
    lines.append("=" * 80)
    lines.append(f"Model Checkpoint : {checkpoint_path if checkpoint_path else 'None (Uninitialized Model)'}")
    if epoch is not None:
        lines.append(f"Epoch            : {epoch}")
    if global_iter is not None:
        lines.append(f"Global Iteration : {global_iter:,}")
    lines.append(f"Input Shape      : Batch Size={batch_size}, Channels=3, Resolution={patch_size}x{patch_size}")
    lines.append(f"Target Device    : {device.upper()}")
    lines.append("-" * 80)

    # 1. PARAMETER COUNT REPORT
    lines.append("\n[1] NUMBER OF PARAMETERS LEARNED")
    lines.append("-" * 80)
    lines.append(f"Total Parameters          : {param_stats['total']:,} ({param_stats['total']/1e6:.4f} Million)")
    lines.append(f"Trainable/Learned Params  : {param_stats['trainable']:,} ({param_stats['trainable']/1e6:.4f} Million)")
    lines.append(f"Non-Trainable Parameters  : {param_stats['non_trainable']:,}")
    lines.append(f"Model Memory (FP32)       : {param_stats['param_bytes_fp32'] / (1024**2):.2f} MB")
    lines.append(f"Model Memory (FP16)       : {param_stats['param_bytes_fp16'] / (1024**2):.2f} MB")
    lines.append("")
    lines.append("Hierarchical Parameter Breakdown:")
    lines.append(f"{'Component':<45} | {'Trainable Params':<18} | {'% of Total':<10}")
    lines.append("-" * 78)
    for comp, stats in param_stats["submodules"].items():
        pct = (stats['trainable'] / param_stats['trainable'] * 100) if param_stats['trainable'] > 0 else 0.0
        lines.append(f"{comp:<45} | {stats['trainable']:>18,} | {pct:>9.2f}%")
    lines.append("-" * 78)

    # 2. FORWARD PASS GFLOPS REPORT
    lines.append("\n[2] NUMBER OF GFLOPS REQUIRED FOR FORWARD PASS")
    lines.append("-" * 80)
    
    fwd_full_gflops = flop_stats['fwd_full_flops'] / 1e9
    fwd_full_gmacs = (flop_stats['fwd_full_flops'] / 2) / 1e9
    
    fwd_emb_gflops = flop_stats['fwd_emb_flops'] / 1e9
    fwd_emb_gmacs = (flop_stats['fwd_emb_flops'] / 2) / 1e9
    
    fwd_ext_gflops = flop_stats['fwd_ext_flops'] / 1e9
    fwd_ext_gmacs = (flop_stats['fwd_ext_flops'] / 2) / 1e9

    nium_gflops = flop_stats['nium_flops'] / 1e9
    dim_gflops = flop_stats['dim_flops'] / 1e9

    lines.append(f"• Full Round-Trip Forward Pass (Embed + Extract) : {fwd_full_gflops:.4f} GFLOPs  ({fwd_full_gmacs:.4f} GMACs)")
    lines.append(f"  └─ Embedding Phase (embed)                   : {fwd_emb_gflops:.4f} GFLOPs  ({fwd_emb_gmacs:.4f} GMACs)")
    lines.append(f"  └─ Extraction Phase (extract)                 : {fwd_ext_gflops:.4f} GFLOPs  ({fwd_ext_gmacs:.4f} GMACs)")
    lines.append("")
    lines.append("Submodule Forward Pass Breakdown:")
    lines.append(f"  └─ NIUM (Noninvertible U-Net Module)          : {nium_gflops:.4f} GFLOPs  ({nium_gflops/fwd_full_gflops*100:.2f}% of Round-Trip)")
    lines.append(f"  └─ DIM (Dense Invertible Module)              : {dim_gflops:.4f} GFLOPs  ({dim_gflops/fwd_full_gflops*100:.2f}% of Round-Trip)")

    # 3. BACKWARD PASS GFLOPS REPORT
    lines.append("\n[3] NUMBER OF GFLOPS REQUIRED FOR BACKWARD PASS")
    lines.append("-" * 80)

    bwd_loss_gflops = flop_stats['bwd_loss_flops'] / 1e9
    bwd_loss_gmacs = (flop_stats['bwd_loss_flops'] / 2) / 1e9

    bwd_full_gflops = flop_stats['bwd_full_flops'] / 1e9
    bwd_full_gmacs = (flop_stats['bwd_full_flops'] / 2) / 1e9

    ratio_loss = bwd_loss_gflops / fwd_full_gflops
    ratio_full = bwd_full_gflops / fwd_full_gflops

    lines.append(f"• Training Loss Backward Pass (dL/dWeight)     : {bwd_loss_gflops:.4f} GFLOPs  ({bwd_loss_gmacs:.4f} GMACs)")
    lines.append(f"  └─ Backward / Forward Ratio                  : {ratio_loss:.2f}x")
    lines.append(f"• Autograd Full Backward Pass (dL/dW + dL/dX)  : {bwd_full_gflops:.4f} GFLOPs  ({bwd_full_gmacs:.4f} GMACs)")
    lines.append(f"  └─ Backward / Forward Ratio                  : {ratio_full:.2f}x")
    lines.append("")
    lines.append(f"Total Training Pass (Forward + Loss Backward)   : {(fwd_full_gflops + bwd_loss_gflops):.4f} GFLOPs")
    lines.append("=" * 80)

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="DenseJIN Profiling Script (GFLOPs & Parameters)")
    parser.add_argument("--checkpoint", "-c", type=str, default=None,
                        help="Path to saved model checkpoint (.pth). Auto-detects latest if omitted.")
    parser.add_argument("--patch_size", type=int, default=128,
                        help="Image resolution patch size (default: 128)")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for FLOP calculation (default: 1)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device for computation (cuda/cpu)")
    parser.add_argument("--save_report", type=str, default=None,
                        help="Path to save the text report output (optional)")

    args = parser.parse_args()

    # 1. Load config and model
    cfg = get_config()
    model = DenseJIN(
        image_channels=cfg.channels,
        num_invertible_blocks=cfg.num_invertible_blocks,
        growth_rate=cfg.dense_growth_rate,
        num_layers=cfg.dense_num_layers,
        clamp=cfg.clamp,
        unet_base_channels=cfg.unet_base_channels,
    )

    ckpt_path = args.checkpoint
    if ckpt_path is None:
        ckpt_path = utils.find_latest_checkpoint(cfg.checkpoints_dir)

    epoch, global_iter = None, None
    if ckpt_path and os.path.exists(ckpt_path):
        epoch, global_iter = utils.load_checkpoint(ckpt_path, model, map_location=args.device)
        print(f"Loaded model checkpoint from: {ckpt_path} (Epoch {epoch}, Iteration {global_iter})")
    else:
        if args.checkpoint:
            print(f"Warning: Specified checkpoint path '{args.checkpoint}' not found. Using initialized model weights.")
        else:
            print("No saved checkpoint found. Using initialized DenseJIN model architecture.")

    # 2. Count Parameters
    param_stats = count_parameters(model)

    # 3. Measure FLOPs
    criterion = DenseJINLoss(cfg.lambda_emb, cfg.lambda_ext, cfg.lambda_freq, cfg.norm_type)
    flop_stats = measure_flops(
        model=model,
        criterion=criterion,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        device=args.device
    )

    # 4. Generate & Display Report
    report = generate_report(
        checkpoint_path=ckpt_path,
        epoch=epoch,
        global_iter=global_iter,
        param_stats=param_stats,
        flop_stats=flop_stats,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        device=args.device
    )

    print("\n" + report)

    if args.save_report:
        with open(args.save_report, "w") as f:
            f.write(report)
        print(f"\nReport successfully saved to: {args.save_report}")


if __name__ == "__main__":
    main()
