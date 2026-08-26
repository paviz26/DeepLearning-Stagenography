import argparse
from pathlib import Path
import torch
from PIL import Image
import torchvision.transforms.functional as TF
from commons.utils.checkpoint import load_checkpoint
from .model import DenseJIN

def main():
    p=argparse.ArgumentParser(); p.add_argument("checkpoint"); p.add_argument("cover"); p.add_argument("secret"); p.add_argument("--output",default="results/DenseJIN/inference"); a=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); ck=torch.load(a.checkpoint,map_location=device); c=ck["config"]; model=DenseJIN(c.get("image_channels",3),c.get("num_blocks",8),c.get("dense_growth",32),c.get("dense_layers",4),c.get("nium_base_channels",32),c.get("clamp",1.)).to(device); load_checkpoint(a.checkpoint,model,None,device); model.eval()
    read=lambda x: TF.to_tensor(Image.open(x).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad(): out=model(read(a.cover),read(a.secret))
    Path(a.output).mkdir(parents=True,exist_ok=True); TF.to_pil_image(out["stego"][0].clamp(0,1).cpu()).save(Path(a.output)/"stego.png"); TF.to_pil_image(out["recovered_secret"][0].clamp(0,1).cpu()).save(Path(a.output)/"recovered_secret.png")
if __name__=="__main__": main()
