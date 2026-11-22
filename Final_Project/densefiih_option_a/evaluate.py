import argparse, yaml, torch
from pathlib import Path
from torch.utils.data import DataLoader
from data import DIV2KPairDataset
from models.network import FIIHDenseJIN
from distortions import apply_channel_attack
from losses import psnr
from utils import device_from_config, save_tensor_image, append_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--split", choices=["val","test"], default="test")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    device = device_from_config(cfg["device"])
    m,e = cfg["model"],cfg["embedding"]
    model = FIIHDenseJIN(blocks=m["coupling_blocks"], hidden_channels=m["hidden_channels"],
        growth_channels=m["growth_channels"], dense_layers=m["dense_layers"],
        clamp_factor=m["clamp_factor"], range_mode=e["range_mode"],
        max_embedding_ratio=e["max_embedding_ratio"], minimum_margin=e["minimum_margin"]).to(device)
    ckpt = args.checkpoint or str(Path(cfg["checkpoint"]["directory"])/"best.pt")
    state = torch.load(ckpt,map_location=device,weights_only=False)
    model.load_state_dict(state["model"]); model.eval()

    d=cfg["data"]
    ds=DIV2KPairDataset(d[f"{args.split}_dir"],d["image_size"],tuple(d["extensions"]),
        training=False,random_crop=d["random_crop_eval"],random_pair=False)
    loader=DataLoader(ds,batch_size=cfg["evaluation"]["batch_size"],shuffle=False,
                      num_workers=d["num_workers"])
    outdir=Path(cfg["output"]["samples_dir"])/args.split
    outdir.mkdir(parents=True,exist_ok=True)
    metric_path=Path(cfg["output"]["metrics_dir"])/f"{args.split}_evaluation.csv"

    for attack in cfg["evaluation"]["attacks"]:
        cover_sum,secret_sum,n=0.0,0.0,0
        for batch in loader:
            cover=batch["cover"].to(device); secret=batch["secret"].to(device)
            with torch.no_grad():
                stego,_=model.encode(cover,secret)
                if attack=="clean":
                    attacked,mask=stego,None
                else:
                    attacked,mask=apply_channel_attack(stego,cfg["distortion"],
                                                       forced=attack,real_jpeg=(attack=="jpeg"))
                recovered=model.decode(attacked,cover,mask,
                    cfg["distortion"]["dropout"]["field_size"])
            cover_sum += psnr(cover,stego)
            secret_sum += psnr(secret,recovered)
            if cfg["evaluation"]["save_images"] and n<12:
                save_tensor_image(cover[0],outdir/f"{attack}_{n:03d}_cover.png")
                save_tensor_image(stego[0],outdir/f"{attack}_{n:03d}_stego.png")
                save_tensor_image(attacked[0],outdir/f"{attack}_{n:03d}_received.png")
                save_tensor_image(recovered[0].clamp(0,1),outdir/f"{attack}_{n:03d}_recovered.png")
            n+=1
        row={"attack":attack,"cover_psnr":cover_sum/max(n,1),
             "secret_psnr":secret_sum/max(n,1),"images":n}
        append_metrics(metric_path,row)
        print(row)


if __name__=="__main__":
    main()
