import argparse, yaml, torch
from PIL import Image
import torchvision.transforms.functional as TF
from models.network import FIIHDenseJIN, detect_dropout_mask
from utils import device_from_config, save_tensor_image


def main():
    p=argparse.ArgumentParser(description="FIIH Option A receiver: requires stego AND matching original cover.")
    p.add_argument("--config",default="config.yaml")
    p.add_argument("--checkpoint",default="results/checkpoints/best.pt")
    p.add_argument("--cover",required=True,help="Original cover image shared with sender.")
    p.add_argument("--stego",required=True,help="Received stego image.")
    p.add_argument("--output",default="recovered_secret.png")
    p.add_argument("--dropout",action="store_true",
                   help="Apply FIIH field-pixel filling; dropped stego pixels must be zeroed.")
    args=p.parse_args()
    cfg=yaml.safe_load(open(args.config))
    device=device_from_config(cfg["device"])
    m,e=cfg["model"],cfg["embedding"]
    model=FIIHDenseJIN(blocks=m["coupling_blocks"],hidden_channels=m["hidden_channels"],
        growth_channels=m["growth_channels"],dense_layers=m["dense_layers"],
        clamp_factor=m["clamp_factor"],range_mode=e["range_mode"],
        max_embedding_ratio=e["max_embedding_ratio"],minimum_margin=e["minimum_margin"]).to(device)
    state=torch.load(args.checkpoint,map_location=device,weights_only=False)
    model.load_state_dict(state["model"]); model.eval()
    size=cfg["data"]["image_size"]
    def load(path):
        im=Image.open(path).convert("RGB")
        im=TF.resize(im,[size,size])
        return TF.to_tensor(im).unsqueeze(0).to(device)
    cover,stego=load(args.cover),load(args.stego)
    if cover.shape != stego.shape:
        raise ValueError("Cover and stego dimensions must match after configured preprocessing.")
    with torch.no_grad():
        mask = detect_dropout_mask(stego) if args.dropout else None
        recovered=model.decode(stego,cover,mask,cfg["distortion"]["dropout"]["field_size"])
    save_tensor_image(recovered[0].clamp(0,1),args.output)
    print(f"Recovered secret written to {args.output}")


if __name__=="__main__":
    main()
