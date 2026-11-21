import argparse, yaml, torch
from pathlib import Path
from torch.utils.data import DataLoader
from models.network import DenseFIIHOptionB
from data import PairedImageDataset
from distortions import apply_distortions
from losses import psnr
from utils import resolve_device, save_image_tensor, append_csv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--split", choices=["val", "test"], default="test")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    device = resolve_device(cfg.get("device", "auto"))
    m = cfg["model"]
    model = DenseFIIHOptionB(base=m["base_channels"], growth=m["growth_channels"],
        dense_layers=m["dense_layers"], coupling_blocks=m["coupling_blocks"],
        enhancement_channels=m["enhancement_channels"],
        use_pre_enhance=m["use_pre_enhance"], use_post_enhance=m["use_post_enhance"],
        image_channels=cfg["data"]["channels"]).to(device)
    checkpoint = args.checkpoint or str(Path(cfg["checkpoint"]["directory"]) / "best.pt")
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    split = cfg["data"][args.split]
    ds = PairedImageDataset(split["cover_dir"], split["secret_dir"],
        cfg["data"]["image_size"], tuple(cfg["data"]["extensions"]))
    loader = DataLoader(ds, batch_size=cfg["evaluation"]["batch_size"], shuffle=False)
    results_dir = Path(cfg["output"]["samples_dir"]) / args.split
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(cfg["output"]["metrics_dir"]) / f"{args.split}_evaluation.csv"
    for attack in cfg["evaluation"]["distortions"]:
        csum, ssum, n = 0.0, 0.0, 0
        for batch in loader:
            cover = batch["cover"].to(device)
            secret = batch["secret"].to(device)
            with torch.no_grad():
                stego = model.encode(cover, secret)
                attacked = stego if attack == "clean" else apply_distortions(
                    stego, cfg["distortion"], force=attack)
                recovered = model.decode(attacked)
            csum += psnr(cover, stego)
            ssum += psnr(secret, recovered)
            if cfg["evaluation"]["save_images"] and n < 8:
                save_image_tensor(stego[0], results_dir / f"{attack}_{n:03d}_stego.png")
                save_image_tensor(recovered[0], results_dir / f"{attack}_{n:03d}_secret.png")
            n += 1
        row = {"attack": attack, "cover_psnr": csum / max(n, 1),
               "secret_psnr": ssum / max(n, 1), "samples": n}
        append_csv(metrics_path, row)
        print(row)


if __name__ == "__main__":
    main()
