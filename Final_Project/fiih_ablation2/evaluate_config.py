"""Fixed, reproducible benchmark for clean and attacked FIIH checkpoints."""
import argparse,csv,json,os,random
import yaml,torch
from data import load_all
from model import FIIH
from robust_attacks import AttackPipeline
from metrics import psnr,ssim

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='config.yaml'); ap.add_argument('--checkpoint',default=''); args=ap.parse_args()
    cfg=yaml.safe_load(open(args.config)); p=cfg['paths']; d=cfg['data']; t=cfg['training']; ev=cfg['evaluation']
    ckpt=args.checkpoint or os.path.join(p['checkpoint_dir'],'best.pt')
    device_name=t.get('device','auto'); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device_name=='auto' else device_name)
    ck=torch.load(ckpt,map_location=device,weights_only=False); model=FIIH(int(t.get('blocks',16)),clamp=float(t.get('clamp',2.0)),sign=t.get('sign','minus')).to(device).eval(); model.load_state_dict(ck['model'])
    test_dir=d.get('test_dir') or d['val_dir']; x=load_all(test_dir,int(d['crop_size']),d.get('max_test_images') or None)
    if len(x)<2: raise RuntimeError('Need at least two images; secret pairing uses the next image in the dataset.')
    pipeline=AttackPipeline(cfg['attacks']); suite=[('clean','none',None)]
    for name, vals in ev['suite'].items():
        for value in vals: suite.append((name,name,float(value)))
    rows=[]; bs=int(ev.get('batch_size',t['batch_size']//2))
    for label,attack,strength in suite:
        acc=[]
        for i in range(0,len(x),bs):
            cover=x[i:i+bs].to(device); secret=x.roll(1,0)[i:i+bs].to(device)
            if not len(cover): continue
            stego=model.make_stego(cover,model.hide(secret)); attacked=stego if label=='clean' else pipeline.apply(stego,attack,strength)
            rec=model.reveal(model.receive_residual(cover,attacked,None))
            acc.append([psnr(stego,cover).mean().item(),ssim(stego.clamp(0,1),cover,True).item(),psnr(rec,secret).mean().item(),ssim(rec.clamp(0,1),secret,True).item()])
        means=[sum(z[j] for z in acc)/len(acc) for j in range(4)]
        row={'attack':label,'strength':strength,'psnr_cover_stego':means[0],'ssim_cover_stego':means[1],'psnr_secret_recovered':means[2],'ssim_secret_recovered':means[3]}; rows.append(row)
        print(f"{label:16s} {str(strength):>7s} | stego PSNR {means[0]:6.2f} SSIM {means[1]:.4f} | secret PSNR {means[2]:6.2f} SSIM {means[3]:.4f}")
    out=p['benchmark_dir']; os.makedirs(out,exist_ok=True)
    with open(os.path.join(out,'metrics.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(out,'summary.json'),'w') as f: json.dump({'checkpoint':ckpt,'test_dir':test_dir,'num_images':len(x),'results':rows},f,indent=2)
    print(f'\nSaved {out}/metrics.csv and summary.json')
if __name__=='__main__': main()
