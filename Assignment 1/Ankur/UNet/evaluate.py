import argparse
from pathlib import Path
import torch
from config import CFG
from dataset import DIV2KPairDataset, split_paths
from commons.models import DCTUNetSteganography
from commons.attacks import AttackPipeline
from train import make_loader, preload_dataset_to_vram, run_epoch
from commons.utils.checkpoint import load_checkpoint

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="results/checkpoints/best_model.pth")
    parser.add_argument("--attacks", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_paths = split_paths(CFG.DATASET_DIR, CFG.SEED)
    ds = DIV2KPairDataset(test_paths, CFG.IMAGE_SIZE, False, CFG.SEED)
    ds = preload_dataset_to_vram(ds, device, "Test split")
    loader = make_loader(ds, shuffle=False)
    model = DCTUNetSteganography(CFG.DCT_COEFFS, CFG.BASE_CHANNELS, CFG.ALPHA).to(device)
    load_checkpoint(args.checkpoint, model, None, device)
    attack = AttackPipeline(CFG.ATTACK_PROBABILITY)
    metrics = run_epoch(model, loader, device, None, attack if args.attacks else None, False)
    print("Test evaluation")
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")

if __name__ == "__main__":
    main()
