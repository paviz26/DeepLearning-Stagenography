import argparse, yaml, torch
from PIL import Image
from pathlib import Path
import torchvision.transforms.functional as TF
from models.network import DenseFIIHOptionB
from dataset import resolve_patch_size
from utils import resolve_device, save_image_tensor


def main():
    p = argparse.ArgumentParser(description="Option-B receiver: decode from stego image only.")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--checkpoint", default="results/checkpoints/best.pt")
    p.add_argument("--stego", required=True)
    p.add_argument("--output", default="recovered_secret.png")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    device = resolve_device(cfg.get("device", "auto"))
    m = cfg["model"]
    model = DenseFIIHOptionB(base=m["base_channels"], growth=m["growth_channels"],
        dense_layers=m["dense_layers"], coupling_blocks=m["coupling_blocks"],
        enhancement_channels=m["enhancement_channels"],
        use_pre_enhance=m["use_pre_enhance"], use_post_enhance=m["use_post_enhance"],
        image_channels=cfg["data"]["channels"]).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    image = Image.open(args.stego).convert("RGB")
    patch_size = resolve_patch_size(cfg["data"])
    image = TF.resize(image, [patch_size, patch_size])
    x = TF.to_tensor(image).unsqueeze(0).to(device)
    with torch.no_grad():
        recovered = model.decode(x)
    save_image_tensor(recovered[0], args.output)
    print(f"Recovered secret saved to {args.output}")


if __name__ == "__main__":
    main()
