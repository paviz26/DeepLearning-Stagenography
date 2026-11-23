"""Config-driven MDF-FIIH training. Resume is automatic from results/checkpoints/last.pt."""
from __future__ import annotations
import csv, glob, json, math, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from distortions import diff_jpeg, field_fill, random_dropout
from metrics import psnr, ssim
from model import FIIH
from wavelet import dwt


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def resolve_dtype(name):
    key = str(name).lower().replace("torch.", "")
    aliases = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16,
               "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}
    if key not in aliases: raise ValueError(f"precision must be float32, float16, or bfloat16; got {name}")
    return aliases[key]


def list_images(folder):
    """Return sorted supported RGB images under one folder."""
    extensions=("*.png","*.jpg","*.jpeg","*.bmp","*.webp")
    paths=[]
    for pattern in extensions:
        paths.extend(glob.glob(str(Path(folder)/pattern)))
        paths.extend(glob.glob(str(Path(folder)/pattern.upper())))
    return sorted(set(paths))


class PairedFolderDataset(Dataset):
    """Pair independently sampled cover/secret images from configured folders."""
    def __init__(self, cover_dir, secret_dir=None, crop=128, train=True, crops_per_image=1, seed=0):
        self.cover_files = list_images(str(cover_dir))
        self.secret_files = list_images(str(secret_dir or cover_dir))
        if not self.cover_files or not self.secret_files:
            raise FileNotFoundError(f"No images found: cover={cover_dir}, secret={secret_dir or cover_dir}")
        self.crop, self.train, self.cpi, self.seed = int(crop), train, int(crops_per_image), int(seed)
    def __len__(self): return max(len(self.cover_files), len(self.secret_files)) * self.cpi
    def _load_crop(self, path, rng):
        img = Image.open(path).convert("RGB"); w,h = img.size; s=self.crop
        if min(w,h)<s:
            scale=s/min(w,h); img=img.resize((math.ceil(w*scale), math.ceil(h*scale)), Image.Resampling.BICUBIC); w,h=img.size
        if self.train:
            x=rng.randint(0,w-s); y=rng.randint(0,h-s)
        else:
            x=max(0,(w-s)//2); y=max(0,(h-s)//2)
        img=img.crop((x,y,x+s,y+s))
        if self.train and rng.random()<0.5: img=img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        a=np.asarray(img,dtype=np.float32)/255.0
        return torch.from_numpy(a).permute(2,0,1).contiguous()
    def __getitem__(self, idx):
        rng=random if self.train else random.Random(self.seed+idx)
        ci=idx%len(self.cover_files); si=(idx*9973)%len(self.secret_files)
        return self._load_crop(self.cover_files[ci],rng), self._load_crop(self.secret_files[si],rng)


class SharedFolderDataset(Dataset):
    """Load one folder of images; pairing is performed by splitting batches in half."""
    def __init__(self, folder, crop=128, train=True, crops_per_image=1, seed=0):
        self.files=list_images(str(folder))
        if not self.files:
            raise FileNotFoundError(f"No images found in shared folder: {folder}")
        self.folder=str(folder)
        self.crop=int(crop); self.train=train
        self.cpi=int(crops_per_image); self.seed=int(seed)
    def __len__(self):
        return len(self.files)*self.cpi
    def __getitem__(self, idx):
        img=Image.open(self.files[idx//self.cpi]).convert("RGB")
        w,h=img.size; s=self.crop
        if min(w,h)<s:
            scale=s/min(w,h)
            img=img.resize((math.ceil(w*scale), math.ceil(h*scale)), Image.Resampling.BICUBIC)
            w,h=img.size
        if self.train:
            x=random.randint(0,w-s); y=random.randint(0,h-s)
        else:
            x=(w-s)//2; y=(h-s)//2
        img=img.crop((x,y,x+s,y+s))
        if self.train and random.random()<0.5:
            img=img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        arr=np.asarray(img,dtype=np.float32)/255.0
        return torch.from_numpy(arr).permute(2,0,1).contiguous()


def split_cover_secret(batch):
    """Split a shared-folder batch into equal cover/secret halves."""
    half=batch.shape[0]//2
    return batch[:half],batch[half:2*half]


def _prob(cfg): return float(cfg.get("probability", 0.0)) if cfg.get("enabled", False) else 0.0


def apply_configured_distortion(stego, cfg):
    """One sampled attack per batch, following the YAML probabilities supplied by the user."""
    root=cfg.get("distortion",{})
    if not root.get("enabled",False) or random.random() >= float(root.get("probability",1.0)):
        return stego, None, "none"
    names=("gaussian","jpeg","dropout","brightness_contrast")
    weights=[_prob(root.get(n,{})) for n in names]
    total=sum(weights)
    if total<=0: return stego,None,"none"
    r=random.random()*total; chosen=names[-1]
    for n,w in zip(names,weights):
        r-=w
        if r<=0: chosen=n; break
    c=root[chosen]
    if chosen=="gaussian":
        std=random.uniform(float(c.get("std_min",0)),float(c.get("std_max",0.025)))
        return (stego+torch.randn_like(stego)*std).clamp(0,1),None,f"gaussian:{std:.4f}"
    if chosen=="jpeg":
        q=random.randint(int(c.get("quality_min",20)),int(c.get("quality_max",90)))
        # diff_jpeg requires H,W divisible by 16; config validation checks crop size.
        return diff_jpeg(stego,q),None,f"jpeg:{q}"
    if chosen=="dropout":
        frac=random.uniform(0,float(c.get("max_fraction",0.10)))
        dropped,mask=random_dropout(stego,frac)
        return dropped,mask,f"dropout:{frac:.4f}"
    b=float(c.get("brightness",0.05)); lo=float(c.get("contrast_min",0.9)); hi=float(c.get("contrast_max",1.1))
    brightness=random.uniform(-b,b); contrast=random.uniform(lo,hi)
    return ((stego-0.5)*contrast+0.5+brightness).clamp(0,1),None,f"brightness_contrast:{contrast:.3f},{brightness:.3f}"


def recover_residual(model, cover, received, mask, cfg):
    residual=model.residual(cover,received)
    if mask is not None:
        field=int(cfg.get("distortion",{}).get("dropout",{}).get("field_size",4))
        if field not in (4,9): raise ValueError("dropout.field_size must be 4 or 9")
        residual=field_fill(residual*mask,mask,k=2 if field==4 else 3,iters=int(cfg.get("distortion",{}).get("dropout",{}).get("fill_iters",2)))
    return residual


def frequency_loss(cover, stego, cfg):
    f=cfg.get("loss",{}).get("frequency",{})
    if not f.get("enabled",True): return cover.new_zeros(())
    # DWT channels are [LL, HL, LH, HH], three channels per subband.
    a,b=dwt(cover.float()),dwt(stego.float())
    ll=float(f.get("ll_weight",1.0)); hl=float(f.get("hl_weight",0.5)); lh=float(f.get("lh_weight",0.5))
    return ll*F.l1_loss(a[:,:3],b[:,:3])+hl*F.l1_loss(a[:,3:6],b[:,3:6])+lh*F.l1_loss(a[:,6:9],b[:,6:9])


def compute_loss(cover,stego,secret,recovered,cfg):
    l=cfg.get("loss",{}); w=l.get("weights",{})
    mse_cs=F.mse_loss(stego.float(),cover.float())
    ssim_cs=1-ssim(stego.float(),cover.float())
    mse_sr=F.mse_loss(recovered.float(),secret.float())
    ssim_sr=1-ssim(recovered.float(),secret.float())
    fdl=frequency_loss(cover,stego,cfg)
    # Robustness is represented by recovery loss on the sampled distorted transmission.
    total=(float(w.get("hide_mse",50))*mse_cs + float(w.get("hide_ssim",50))*ssim_cs +
           float(w.get("recover_mse",1))*mse_sr + float(w.get("recover_ssim",1))*ssim_sr +
           float(w.get("frequency",1))*fdl)
    return total,{"hide_mse":mse_cs.item(),"hide_ssim":ssim_cs.item(),"recover_mse":mse_sr.item(),
                  "recover_ssim":ssim_sr.item(),"frequency":fdl.item()}


def save_grid(path, cover, secret, stego, recovered):
    from PIL import Image, ImageDraw
    tensors=[cover[0],secret[0],stego[0],recovered[0]]; labels=["cover","secret","stego","recovered"]
    ims=[]
    for t,label in zip(tensors,labels):
        arr=(t.detach().float().cpu().clamp(0,1).permute(1,2,0).numpy()*255).round().astype(np.uint8)
        im=Image.fromarray(arr); ims.append((im,label))
    w,h=ims[0][0].size; canvas=Image.new("RGB",(w*4,h+24),"white"); d=ImageDraw.Draw(canvas)
    for i,(im,label) in enumerate(ims): canvas.paste(im,(i*w,24)); d.text((i*w+4,4),label,fill="black")
    canvas.save(path)


def make_dirs(root):
    for name in ("checkpoints","metrics","plots","samples"):(root/name).mkdir(parents=True,exist_ok=True)


def save_plots(csv_path, out_dir):
    try:
        import matplotlib.pyplot as plt
        rows=list(csv.DictReader(open(csv_path)))
        if not rows:return
        for key in ("train_loss","val_recovery_psnr","val_stego_psnr"):
            vals=[float(r[key]) for r in rows if r.get(key)]
            if not vals:continue
            plt.figure(); plt.plot(range(len(vals)),vals); plt.xlabel("validation epoch" if key.startswith("val") else "epoch"); plt.ylabel(key); plt.grid(True,alpha=.3)
            plt.tight_layout(); plt.savefig(out_dir/f"{key}.png",dpi=140); plt.close()
    except Exception as e: print(f"[plot warning] {e}")


def main(config_path="config.yaml"):
    cfg=yaml.safe_load(Path(config_path).read_text())
    seed_all(int(cfg.get("seed",42)))
    dcfg=cfg["data"]; tcfg=cfg["training"]; mcfg=cfg.get("model",{})
    crop=int(dcfg.get("crop_size",128))
    if crop%16: raise ValueError("data.crop_size must be divisible by 16 for differentiable JPEG")
    device_name=tcfg.get("device","auto")
    device=torch.device("cuda" if device_name=="auto" and torch.cuda.is_available() else ("cpu" if device_name=="auto" else device_name))
    if device.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    dtype=resolve_dtype(tcfg.get("precision","float32"))
    if device.type=="cpu" and dtype==torch.float16: raise ValueError("CPU float16 training is unsupported; use float32 or bfloat16")
    amp=(dtype!=torch.float32)
    amp_dtype=dtype
    root=Path(cfg.get("output_dir","results")); make_dirs(root); ckpt_dir=root/"checkpoints"; metrics_dir=root/"metrics"; plots_dir=root/"plots"; samples_dir=root/"samples"
    model=FIIH(n_blocks=int(mcfg.get("blocks",8)),clamp=float(mcfg.get("clamp",2.0)),sign=mcfg.get("sign","minus"),
               feature_mode=mcfg.get("feature_mode","mfi_multilevel"),growth=int(mcfg.get("growth",16)),
               enhance=bool(mcfg.get("enhance",False))).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=float(tcfg.get("learning_rate",2e-4)),weight_decay=float(tcfg.get("weight_decay",0.0)))
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=float(tcfg.get("lr_factor",0.5)),patience=int(tcfg.get("lr_patience",4)))
    scaler=torch.amp.GradScaler("cuda",enabled=(device.type=="cuda" and dtype==torch.float16))
    last=ckpt_dir/"last.pt"; start_epoch=0; best=-float("inf"); bad=0
    resume=bool(tcfg.get("auto_resume",True)) and last.exists()
    if resume:
        state=torch.load(last,map_location=device,weights_only=False)
        # Refuse silent architecture mismatch.
        if state.get("model_config")!=mcfg: raise RuntimeError("Checkpoint model config differs from config.yaml. Use a new output_dir or restore the matching config.")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"]); sched.load_state_dict(state["scheduler"])
        if "scaler" in state: scaler.load_state_dict(state["scaler"])
        start_epoch=int(state["epoch"])+1; best=float(state.get("best_score",best)); bad=int(state.get("bad_epochs",0))
        print(f"Auto-resumed {last} at epoch {start_epoch} on {device}; checkpoint may have been created on another device.")
    elif tcfg.get("resume_from"):
        state=torch.load(tcfg["resume_from"],map_location=device,weights_only=False); model.load_state_dict(state["model"]); start_epoch=int(state.get("epoch",-1))+1
        if "optimizer" in state: opt.load_state_dict(state["optimizer"])
        if "scheduler" in state: sched.load_state_dict(state["scheduler"])
        print(f"Resumed explicit checkpoint at epoch {start_epoch}")

    def resolve_folder(folder):
        folder=Path(folder)
        if folder.is_absolute():
            return folder
        return Path(dcfg.get("data_root",".")).expanduser()/folder

    def split_ds(key,train):
        sc=dcfg[key]
        if sc.get("folder"):
            folder=resolve_folder(sc["folder"])
            ds=SharedFolderDataset(folder,crop,train,int(sc.get("crops_per_image",1)),int(cfg.get("seed",42)))
            return ds,True
        ds=PairedFolderDataset(resolve_folder(sc["cover_dir"]),resolve_folder(sc["secret_dir"]) if sc.get("secret_dir") else None,crop,train,
                               int(sc.get("crops_per_image",1)),int(cfg.get("seed",42)))
        return ds,False
    train_ds,train_shared=split_ds("train",True)
    val_ds,val_shared=split_ds("val",False)
    test_result=split_ds("test",False) if dcfg.get("test") and (dcfg["test"].get("folder") or dcfg["test"].get("cover_dir")) else None
    test_ds,test_shared=test_result if test_result else (None,None)
    workers=int(tcfg.get("workers",4)); bs=int(tcfg.get("batch_size",8))
    train_bs=bs*2 if train_shared else bs
    val_bs=bs*2 if val_shared else bs
    test_bs=bs*2 if test_shared else bs
    train_dl=DataLoader(train_ds,batch_size=train_bs,shuffle=True,drop_last=train_shared,num_workers=workers,pin_memory=device.type=="cuda")
    val_dl=DataLoader(val_ds,batch_size=val_bs,shuffle=False,drop_last=False,num_workers=workers,pin_memory=device.type=="cuda")
    test_dl=DataLoader(test_ds,batch_size=test_bs,shuffle=False,drop_last=False,num_workers=workers,pin_memory=device.type=="cuda") if test_ds else None
    csv_path=metrics_dir/"training.csv"; fields=["epoch","train_loss","val_loss","val_stego_psnr","val_recovery_psnr","val_stego_ssim","val_recovery_ssim","lr"]
    if not resume or not csv_path.exists():
        with open(csv_path,"w",newline="") as f: csv.DictWriter(f,fieldnames=fields).writeheader()
    else:
        rows=list(csv.DictReader(open(csv_path))); rows=[r for r in rows if int(r["epoch"])<start_epoch]
        with open(csv_path,"w",newline="") as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

    def pass_loader(loader,training,shared=False,epoch=0):
        model.train(training); sums={}; n=0; all_ps=[]; sample=None
        for batch in loader:
            if shared:
                cover,secret=split_cover_secret(batch)
                if cover.shape[0]==0:
                    continue
            else:
                cover,secret=batch
            cover=cover.to(device,non_blocking=True); secret=secret.to(device,non_blocking=True)
            if training: opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=amp_dtype,enabled=amp):
                se=model.hide(secret); stego=model.make_stego(cover,se)
                received,mask,attack=apply_configured_distortion(stego,cfg) if training else (stego,None,"none")
                residual=recover_residual(model,cover,received,mask,cfg)
                recovered=model.reveal(residual)
                with torch.autocast(device_type=device.type, enabled=False):
                    loss,parts=compute_loss(cover.float(),stego.float(),secret.float(),recovered.float(),cfg)
            if training:
                if not torch.isfinite(loss): continue
                scaler.scale(loss).backward()
                if float(tcfg.get("grad_clip",1.0))>0:
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),float(tcfg["grad_clip"]))
                scaler.step(opt); scaler.update()
            sums["loss"]=sums.get("loss",0)+loss.item()
            for k,v in parts.items(): sums[k]=sums.get(k,0)+v
            all_ps.append((psnr(stego.detach().float(),cover.float()).mean().item(),psnr(recovered.detach().float(),secret.float()).mean().item(),ssim(stego.detach().float(),cover.float()).item(),ssim(recovered.detach().float(),secret.float()).item()))
            n+=1
            if sample is None: sample=(cover.detach(),secret.detach(),stego.detach(),recovered.detach())
        if n==0: raise RuntimeError("No batches processed. Ensure batch_size fits the dataset and drop_last is not empty.")
        out={k:v/n for k,v in sums.items()}; out.update({"stego_psnr":float(np.mean([x[0] for x in all_ps])),"recovery_psnr":float(np.mean([x[1] for x in all_ps])),"stego_ssim":float(np.mean([x[2] for x in all_ps])),"recovery_ssim":float(np.mean([x[3] for x in all_ps]))})
        return out,sample

    epochs=int(tcfg.get("epochs",100)); patience=int(tcfg.get("patience",15)); save_every=int(tcfg.get("save_every",5))
    try:
        for epoch in range(start_epoch,epochs):
            tic=time.time(); tr,_=pass_loader(train_dl,True,train_shared,epoch); va,sample=pass_loader(val_dl,False,val_shared,epoch)
            sched.step(va["recovery_psnr"]); lr=opt.param_groups[0]["lr"]
            row={"epoch":epoch,"train_loss":tr["loss"],"val_loss":va["loss"],"val_stego_psnr":va["stego_psnr"],"val_recovery_psnr":va["recovery_psnr"],"val_stego_ssim":va["stego_ssim"],"val_recovery_ssim":va["recovery_ssim"],"lr":lr}
            with open(csv_path,"a",newline="") as f: csv.DictWriter(f,fieldnames=fields).writerow(row)
            save_grid(samples_dir/f"epoch_{epoch+1:04d}.png",*sample)
            score=va["recovery_psnr"]
            if score>best:
                best=score; bad=0
                torch.save({"model":model.state_dict(),"model_config":mcfg,"epoch":epoch,"best_score":best},ckpt_dir/"best.pt")
            else: bad+=1
            state={"model":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":sched.state_dict(),"scaler":scaler.state_dict(),"model_config":mcfg,"config":cfg,"epoch":epoch,"best_score":best,"bad_epochs":bad}
            torch.save(state,last)
            if save_every>0 and (epoch+1)%save_every==0: torch.save(state,ckpt_dir/f"epoch_{epoch+1:04d}.pt")
            save_plots(csv_path,plots_dir)
            print(f"Epoch {epoch+1}/{epochs} | train {tr['loss']:.5f} | val rec PSNR {va['recovery_psnr']:.2f} dB | stego PSNR {va['stego_psnr']:.2f} dB | {time.time()-tic:.1f}s | bad {bad}/{patience}",flush=True)
            (metrics_dir/"latest_metrics.json").write_text(json.dumps({"train":tr,"validation":va,"epoch":epoch},indent=2))
            if patience>0 and bad>=patience:
                print(f"Early stopping: validation recovery PSNR did not improve for {patience} epochs."); break
    except KeyboardInterrupt:
        print("\nInterrupted. Saving the latest epoch-complete state; restart with the same config to auto-resume.")
    if test_dl:
        best_path=ckpt_dir/"best.pt"
        if best_path.exists():
            state=torch.load(best_path,map_location=device,weights_only=False); model.load_state_dict(state["model"])
        te,_=pass_loader(test_dl,False,test_shared)
        (metrics_dir/"test_metrics.json").write_text(json.dumps(te,indent=2)); print("Test:",te)
    print(f"Finished. Outputs are in {root.resolve()}")

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--config",default="config.yaml"); a=p.parse_args(); main(a.config)
