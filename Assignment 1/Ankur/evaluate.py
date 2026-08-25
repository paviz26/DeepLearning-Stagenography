import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from config import CFG
from dataset import DIV2KPairDataset, split_paths
from models import DCTUNetSteganography
from attacks import AttackPipeline
from train import run_epoch
from utils.checkpoint import load_checkpoint

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="results/checkpoints/best_model.pth")
    parser.add_argument("--attacks", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_paths = split_paths(CFG.DATASET_DIR, CFG.SEED)
    ds = DIV2KPairDataset(test_paths, CFG.IMAGE_SIZE, False, CFG.SEED)
    loader = DataLoader(ds, batch_size=CFG.BATCH_SIZE, shuffle=False,
                        num_workers=CFG.NUM_WORKERS,
                        pin_memory=torch.cuda.is_available(),
                        persistent_workers=CFG.NUM_WORKERS > 0)
    model = DCTUNetSteganography(CFG.DCT_COEFFS, CFG.BASE_CHANNELS, CFG.ALPHA).to(device)
    load_checkpoint(args.checkpoint, model, None, device)
    attack = AttackPipeline(CFG.ATTACK_PROBABILITY)
    metrics = run_epoch(model, loader, device, None, attack if args.attacks else None, False)
    print("Test evaluation")
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")

if __name__ == "__main__":
    main()
