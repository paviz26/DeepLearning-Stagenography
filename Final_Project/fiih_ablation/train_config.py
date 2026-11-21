"""Config-driven robust FIIH training. Keeps model.py and its architecture unchanged."""
import argparse, csv, os, random, time
import yaml
import torch
from torch.utils.data import DataLoader
from data import CropDataset, load_all
from model import FIIH
from metrics import fiih_loss, psnr, ssim
from robust_attacks import AttackPipeline


def seed_all(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def precision_setup(name):
    name = name.lower()
    if name == 'bf32': name = 'tf32'  # bf32 is not a standard PyTorch dtype; interpret as TF32 math mode.
    if name == 'tf32':
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        return None, False
    if name == 'fp32': return None, False
    if name == 'fp16': return torch.float16, True
    if name == 'bf16': return torch.bfloat16, False
    raise ValueError('precision must be fp32, fp16, bf16, or tf32 (bf32 alias)')


@torch.no_grad()
def validate(model, x, device, pipeline, batch_size, precision, attack_suite=None):
    model.eval(); rows=[]
    attacks = attack_suite or [('clean', None, None)]
    for name, forced, strength in attacks:
        vals=[]
        for i in range(0, len(x), batch_size):
            cover=x[i:i+batch_size].to(device); secret=x.roll(1,0)[i:i+batch_size].to(device)
            if len(cover)==0: continue
            with torch.autocast(device_type=device.type, dtype=precision, enabled=precision is not None):
                stego=model.make_stego(cover, model.hide(secret))
                attacked=stego if name=='clean' else pipeline.apply(stego, forced, strength)
                rec=model.reveal(model.receive_residual(cover, attacked, None))
            vals.append((psnr(stego.float(),cover.float()).mean().item(), ssim(stego.float().clamp(0,1),cover.float(),True).item(),
                         psnr(rec.float(),secret.float()).mean().item(), ssim(rec.float().clamp(0,1),secret.float(),True).item()))
        if vals:
            m=[sum(v[j] for v in vals)/len(vals) for j in range(4)]
            rows.append({'attack':name,'strength':strength,'psnr_cover_stego':m[0],'ssim_cover_stego':m[1],
                         'psnr_secret_recovered':m[2],'ssim_secret_recovered':m[3]})
    model.train(); return rows


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='config.yaml'); ap.add_argument('--resume',default=''); ap.add_argument('--init',default='')
    args=ap.parse_args(); cfg=yaml.safe_load(open(args.config))
    seed_all(cfg['training'].get('seed',42)); device_name=cfg['training'].get('device','auto'); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device_name=='auto' else device_name)
    amp_dtype, scaler_on=precision_setup(cfg['training'].get('precision','fp32'))
    d=cfg['data']; t=cfg['training']; p=cfg['paths']; os.makedirs(p['output_dir'],exist_ok=True); os.makedirs(p['checkpoint_dir'],exist_ok=True)
    size=int(d['crop_size']); bs=int(t['batch_size'])
    if bs < 2 or bs % 2: raise ValueError('batch_size must be an even number >= 2; half batch is cover and half secret')
    if size % 16: raise ValueError('crop_size must be divisible by 16 (FIIH wavelet/JPEG requirement)')
    train_ds=CropDataset(d['train_dir'],size,int(d.get('crops_per_image',8)),True,int(t.get('seed',42)))
    train_dl=DataLoader(train_ds,batch_size=bs,shuffle=True,drop_last=True,num_workers=int(t.get('workers',4)),pin_memory=device.type=='cuda')
    val_x=load_all(d['val_dir'],size,d.get('max_val_images') or None)
    model=FIIH(int(t.get('blocks',16)),clamp=float(t.get('clamp',2.0)),sign=t.get('sign','minus')).to(device)
    init=args.init or t.get('init_checkpoint','')
    if init: model.load_state_dict(torch.load(init,map_location=device,weights_only=False)['model'])
    opt=torch.optim.Adam(model.parameters(),lr=float(t['learning_rate']),betas=tuple(t.get('betas',[0.9,0.999])),weight_decay=float(t.get('weight_decay',0.0)))
    sched=torch.optim.lr_scheduler.StepLR(opt,int(t.get('lr_step',30)),float(t.get('lr_gamma',0.5)))
    scaler=torch.amp.GradScaler('cuda',enabled=(scaler_on and device.type=='cuda'))
    start=0; best=-1e9
    resume=args.resume or t.get('resume_checkpoint','')
    if resume:
        ck=torch.load(resume,map_location=device,weights_only=False); model.load_state_dict(ck['model']); start=ck.get('epoch',-1)+1
        if 'optimizer' in ck: opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler'])
        best=ck.get('best',best)
    pipeline=AttackPipeline(cfg['attacks']); weights=tuple(t.get('loss_weights',[50,50,1,1])); epochs=int(t['epochs'])
    log_path=os.path.join(p['output_dir'],'training_log.csv'); write_header=not os.path.exists(log_path) or start==0
    with open(log_path,'w' if write_header else 'a',newline='') as f:
        wr=csv.writer(f)
        if write_header: wr.writerow(['epoch','loss','val_clean_secret_psnr','val_clean_stego_psnr','lr','attack_counts'])
        for epoch in range(start,epochs):
            model.train(); total=0.; n=0; counts={}
            ramp=min(1.0,(epoch+1)/max(1,int(cfg['attacks'].get('warmup_epochs',20))))
            for step,imgs in enumerate(train_dl):
                imgs=imgs.to(device,non_blocking=True); half=bs//2; cover,secret=imgs[:half],imgs[half:]
                attack,strength=pipeline.sample(ramp=ramp)
                counts[attack]=counts.get(attack,0)+1
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,dtype=amp_dtype,enabled=amp_dtype is not None):
                    stego=model.make_stego(cover,model.hide(secret))
                    attacked=pipeline.apply(stego,attack,strength)
                    rec=model.reveal(model.receive_residual(cover,attacked,None))
                    loss,_=fiih_loss(cover.float(),stego.float(),secret.float(),rec.float(),weights)
                if not torch.isfinite(loss): continue
                scaler.scale(loss).backward()
                if float(t.get('grad_clip',10.0))>0:
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),float(t['grad_clip']))
                scaler.step(opt); scaler.update(); total+=loss.item(); n+=1
                if step % int(t.get('log_every',50))==0: print(f"epoch {epoch+1}/{epochs} step {step}/{len(train_dl)} loss={loss.item():.5f} attack={attack}:{strength}",flush=True)
            sched.step()
            clean=validate(model,val_x,device,pipeline,int(t.get('eval_batch_size',bs//2)),amp_dtype,[('clean','none',None)])[0]
            score=clean['psnr_secret_recovered']+min(clean['psnr_cover_stego'],float(t.get('stego_psnr_cap',50)))
            ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'epoch':epoch,'best':max(best,score),'config':cfg}
            torch.save(ck,os.path.join(p['checkpoint_dir'],'last.pt'))
            if score>best: best=score; ck['best']=best; torch.save(ck,os.path.join(p['checkpoint_dir'],'best.pt'))
            wr.writerow([epoch+1,total/max(1,n),clean['psnr_secret_recovered'],clean['psnr_cover_stego'],opt.param_groups[0]['lr'],str(counts)]); f.flush()
            print(f"Epoch {epoch+1}: mean_loss={total/max(1,n):.5f}; clean secret PSNR={clean['psnr_secret_recovered']:.2f}; best={best:.2f}; attacks={counts}")
    # Optional final test-set benchmark after training.
    if d.get('test_dir'):
        print('Training complete. Run evaluate_config.py for the full fixed attack benchmark.')

if __name__=='__main__': main()
