#!/usr/bin/env python
import torch
import torch.nn
import torch.optim
import calculate_PSNR_SSIM
import numpy as np
from model import *
import config as c
from torch.utils.tensorboard import SummaryWriter
import datasets
import viz
import warnings
from util import attack, gauss_noise, mse_loss, computePSNR, dwt, iwt
import torchvision
import os
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 网络参数数量

def load(net, optim, name, load_opt=True):
    state_dicts = torch.load(name)
    network_state_dict = {k: v for k, v in state_dicts['net'].items() if 'tmp_var' not in k}
    net.load_state_dict(network_state_dict)
    if load_opt == True:
        optim.load_state_dict(state_dicts['opt'])
    return net, optim


def embed_attack(net, input_img, attack_method):
    #################
    #    forward:   #
    #################
    output = net(input_img)
    output_container = output.narrow(1, 0, 4 * c.channels_in)
    output_z = output.narrow(1, 4 * c.channels_in, output.shape[1] - 4 * c.channels_in)
    output_z = gauss_noise(output_z.shape)
    container_img = iwt(output_container)

    #################
    #   attack:   #
    #################
    attack_container = attack(container_img, attack_method)
    input_container = dwt(attack_container)

    return container_img, attack_container, output_z, output_container, input_container


def save_validation_samples(epoch, host, secret, container, extracted, batch_index):
    """Save named images and a side-by-side comparison for this validation batch."""
    epoch_name = f'epoch_{epoch:05d}' if isinstance(epoch, (int, np.integer)) else f'epoch_{epoch}'
    epoch_dir = os.path.join(c.IMAGE_PATH, epoch_name)
    os.makedirs(epoch_dir, exist_ok=True)
    labels = ('host', 'secret', 'stego', 'recovered_secret')
    tensors = (host, secret, container, extracted)
    for sample_index in range(host.shape[0]):
        prefix = f'batch_{batch_index:05d}_sample_{sample_index}'
        for label, tensor in zip(labels, tensors):
            torchvision.utils.save_image(tensor[sample_index].clamp(0, 1),
                                         os.path.join(epoch_dir, f'{prefix}_{label}.png'))
        comparison = torch.cat([tensor[sample_index:sample_index + 1].clamp(0, 1)
                                for tensor in tensors], dim=0)
        torchvision.utils.save_image(comparison, os.path.join(epoch_dir, f'{prefix}_comparison.png'),
                                     nrow=4, padding=4)


def batch_metrics(prediction, target):
    """DenseJIN-style image metrics for images in [0, 1]."""
    import torch.nn.functional as F
    prediction, target = prediction.float().clamp(0, 1), target.float().clamp(0, 1)
    diff = (prediction - target) * 255.0
    mse = diff.square().mean()
    psnr = 100.0 if mse.item() == 0 else (10 * torch.log10(255.0 ** 2 / mse)).item()
    # Gaussian-window SSIM, matching DenseJIN's metric implementation.
    channel, dtype, device = prediction.shape[1], prediction.dtype, prediction.device
    coords = torch.arange(11, dtype=dtype, device=device) - 5
    gaussian = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2)); gaussian /= gaussian.sum()
    window = (gaussian[:, None] @ gaussian[None, :]).expand(channel, 1, 11, 11).contiguous()
    mu_x = F.conv2d(prediction, window, padding=5, groups=channel)
    mu_y = F.conv2d(target, window, padding=5, groups=channel)
    vx = F.conv2d(prediction.square(), window, padding=5, groups=channel) - mu_x.square()
    vy = F.conv2d(target.square(), window, padding=5, groups=channel) - mu_y.square()
    cov = F.conv2d(prediction * target, window, padding=5, groups=channel) - mu_x * mu_y
    ssim = (((2 * mu_x * mu_y + .01 ** 2) * (2 * cov + .03 ** 2)) /
            ((mu_x.square() + mu_y.square() + .01 ** 2) * (vx + vy + .03 ** 2))).mean().item()
    return {'psnr': psnr, 'ssim': ssim, 'mae': diff.abs().mean().item(),
            'rmse': torch.sqrt(mse).item()}


PLOT_SPECS = [
    ('loss_total', 'Total loss', 'loss_total.png'),
    ('loss_c', 'Embedding loss (cover)', 'loss_emb.png'),
    ('loss_s', 'Extraction loss (secret)', 'loss_ext.png'),
    ('psnr_c', 'Cover/Stego PSNR (dB)', 'psnr_cover_stego.png'),
    ('psnr_s', 'Secret/Recovery PSNR (dB)', 'psnr_secret_recovery.png'),
    ('ssim_c', 'Cover/Stego SSIM', 'ssim_cover_stego.png'),
    ('ssim_s', 'Secret/Recovery SSIM', 'ssim_secret_recovery.png'),
    ('mae_c', 'Cover/Stego MAE', 'mae_cover_stego.png'),
    ('mae_s', 'Secret/Recovery MAE', 'mae_secret_recovery.png'),
    ('rmse_c', 'Cover/Stego RMSE', 'rmse_cover_stego.png'),
    ('rmse_s', 'Secret/Recovery RMSE', 'rmse_secret_recovery.png'),
]


def write_epoch_metrics(epoch, train_metrics, val_metrics):
    metrics_dir = os.path.join(c.RESULTS_PATH, 'metrics')
    plots_dir = os.path.join(c.RESULTS_PATH, 'plots')
    os.makedirs(metrics_dir, exist_ok=True); os.makedirs(plots_dir, exist_ok=True)
    path = os.path.join(metrics_dir, 'metrics.csv')
    row = {'epoch': epoch}
    row.update({f'train_{k}': v for k, v in train_metrics.items()})
    row.update({f'val_{k}': v for k, v in val_metrics.items()})
    exists = os.path.isfile(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists: writer.writeheader()
        writer.writerow(row)
    with open(path, newline='') as f: rows = list(csv.DictReader(f))
    epochs = [int(r['epoch']) for r in rows]
    for key, title, filename in PLOT_SPECS:
        plt.figure(figsize=(6, 4))
        for split, style in (('train', '-'), ('val', '--')):
            col = f'{split}_{key}'
            if col in rows[0]:
                plt.plot(epochs, [float(r[col]) for r in rows], style, marker='o', markersize=2, label=split)
        plt.xlabel('Epoch'); plt.ylabel(title); plt.title(title); plt.legend(); plt.grid(True, alpha=.3)
        plt.tight_layout(); plt.savefig(os.path.join(plots_dir, filename), dpi=150); plt.close()
    plt.figure(figsize=(7, 5))
    for key, label in (('loss_c', 'L_emb'), ('loss_s', 'L_ext'), ('loss_total', 'L_total')):
        for split, style in (('train', '-'), ('val', '--')):
            col = f'{split}_{key}'
            if col in rows[0]: plt.plot(epochs, [float(r[col]) for r in rows], style, label=f'{label} ({split})')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Training & validation losses'); plt.legend(fontsize=8); plt.grid(True, alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(plots_dir, 'all_losses.png'), dpi=150); plt.close()

def train_epoch(net, step, optim=None, attack_method=None, i_epoch=None, writer=None, mode='train', lam=(1.0, 1.0), device='cuda', scaler=None):
    r_loss_list, g_loss_list, pre_loss_list, post_loss_list, psnr_c, psnr_s, total_loss_list = [], [], [], [], [], [], []
    metric_values = {f'{name}_{suffix}': [] for suffix in ('c', 's') for name in ('psnr', 'ssim', 'mae', 'rmse')}
    lam_c, lam_s = lam
    if mode != 'train':
        dataloader = datasets.testloader
        net.eval()
    else:
        dataloader = datasets.trainloader
        net.train()

    for i_batch, data in enumerate(dataloader):
        data = data.to(device)
        num = data.shape[0] // 2
        host = data[:num]
        secret = data[num:num * 2]
        host_input = dwt(host)
        secret_input = dwt(secret)

        input_img = torch.cat((host_input, secret_input), 1)
        with torch.cuda.amp.autocast(enabled=c.fp16_training and str(device).startswith('cuda')):
            steg_img, attack_container, output_z, output_container, input_container = embed_attack(net, input_img, attack_method)

        if step == 1 or step == 2:
            input_container = net.pre_enhance(attack_container)
            input_container = dwt(input_container)

        #################
        #   backward:   #
        #################
        with torch.cuda.amp.autocast(enabled=c.fp16_training and str(device).startswith('cuda')):
            output_rev = torch.cat((input_container, output_z), 1)
            output_image = net(output_rev, rev=True)
            extracted = output_image.narrow(1, 4 * c.channels_in,
                                             output_image.shape[1] - 4 * c.channels_in)
            extracted = iwt(extracted)
            if step == 1 or step == 2:
                extracted = net.post_enhance(extracted)


        #################
        #     loss:     #
        #################

        # The model runs under FP16 autocast, while summed MSE stays FP32 to
        # avoid overflow for image-sized reductions.
        c_loss = mse_loss(steg_img.float(), host.float())
        s_loss = mse_loss(extracted.float(), secret.float())

        extracted = extracted.clip(0, 1)
        secret = secret.clip(0, 1)
        host = host.clip(0, 1)
        container = steg_img.clip(0, 1)

        metric_s = batch_metrics(extracted, secret)
        metric_c = batch_metrics(steg_img, host)
        psnr_temp = metric_s['psnr']
        psnr_s.append(psnr_temp)
        psnr_temp_c = metric_c['psnr']
        psnr_c.append(psnr_temp_c)

        if step == 1:
            total_loss = s_loss
        elif step == 0 or step == 2:
            total_loss = lam_s * s_loss + lam_c * c_loss


        if mode == 'train':
            if scaler is not None and scaler.is_enabled():
                scaler.scale(total_loss).backward()
                scaler.step(optim)
                scaler.update()
            else:
                total_loss.backward()
                optim.step()
            optim.zero_grad()

        elif mode == 'test':
            save_validation_samples('test', host, secret, container, extracted, i_batch)

        if mode == 'val':
            save_validation_samples(i_epoch, host, secret, container, extracted, i_batch)

        g_loss_list.append(c_loss.item())
        r_loss_list.append(s_loss.item())
        total_loss_list.append(total_loss.item())

        if mode != 'test':
            for suffix, metrics in (('c', metric_c), ('s', metric_s)):
                for metric_name, metric_value in metrics.items():
                    metric_values[f'{metric_name}_{suffix}'].append(metric_value)

    if mode == 'val':
        before = 'val_'
    else:
        before = ''

    if mode != 'test':
        writer.add_scalars(f"{before}c_loss", {f"{before}guide loss": np.mean(g_loss_list)}, i_epoch)
        writer.add_scalars(f"{before}s_loss", {f"{before}rev loss": np.mean(r_loss_list)}, i_epoch)
        writer.add_scalars(f"{before}PSNR_S", {f"{before}average psnr": np.mean(psnr_s)}, i_epoch)
        writer.add_scalars(f"{before}PSNR_C", {f"{before}average psnr": np.mean(psnr_c)}, i_epoch)
        writer.add_scalars(f"{before}Loss", {f"{before}Loss": np.mean(total_loss_list)}, i_epoch)

    summary = {key: float(np.mean(values)) for key, values in metric_values.items()}
    summary.update(loss_c=float(np.mean(g_loss_list)), loss_s=float(np.mean(r_loss_list)),
                   loss_total=float(np.mean(total_loss_list)))
    return (np.mean(total_loss_list), summary) if mode != 'test' else np.mean(total_loss_list)



def train(net, step, optim, weight_scheduler, attack_method, start_epoch, end_epoch, visualizer=None, expinfo='', lam=(1.0, 1.0)):

    os.makedirs(c.MODEL_PATH, exist_ok=True)
    os.makedirs(c.IMAGE_PATH, exist_ok=True)
    os.makedirs('final_state', exist_ok=True)
    writer = SummaryWriter(comment=expinfo, filename_suffix="steg")
    val_loss = 0.0
    scaler = torch.cuda.amp.GradScaler(enabled=c.fp16_training and torch.cuda.is_available())
    best_val_loss = float('inf')
    epochs_without_improvement = 0

    for i_epoch in range(start_epoch + 1, end_epoch + 1):

        #################
        #     train:    #
        #################
        train_loss, train_metrics = train_epoch(net, step, optim, attack_method, i_epoch, writer=writer, lam=lam, scaler=scaler)

        #################
        #     val:    #
        #################
        if i_epoch % c.val_freq == 0:
            with torch.no_grad():
                val_loss, val_metrics = train_epoch(net, step, optim, attack_method, i_epoch, mode='val', writer=writer, lam=lam)
                write_epoch_metrics(i_epoch, train_metrics, val_metrics)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                torch.save({'opt': optim.state_dict(), 'net': net.state_dict()},
                           c.MODEL_PATH + f'{expinfo}_best.pt')
            else:
                epochs_without_improvement += 1

        info = [np.round(train_loss, 2), np.round(val_loss, 2), np.round(np.log10(optim.param_groups[0]['lr']), 2), attack_method]

        viz.show_loss(visualizer, info)

        if i_epoch > 0 and (i_epoch % c.SAVE_freq) == 0:
            torch.save({'opt': optim.state_dict(),
                        'net': net.state_dict()}, c.MODEL_PATH + 'model_checkpoint_%.5i' % i_epoch + '.pt')

        weight_scheduler.step()

        if epochs_without_improvement >= c.patience:
            print(f'Early stopping after {epochs_without_improvement} epochs without validation improvement.')
            break

    torch.save({'opt': optim.state_dict(),
                'net': net.state_dict()}, f'final_state/{expinfo}.pt')
    writer.close()


def model_init(step, load_path='', load_opt=True):
    net = PRIS(in_1=3, in_2=3)
    if step == 0:
        lr = c.lr
        for name, para in net.named_parameters():
            if 'inbs' in name:
                para.requires_grad = True
            elif 'enhance' in name:
                para.requires_grad = False

    elif step == 1:
        lr = c.lr
        for name, para in net.named_parameters():
            if 'inbs' in name:
                para.requires_grad = False
            elif 'enhance' in name:
                para.requires_grad = True
    elif step == 2:
        lr = c.lr * 0.1
        for name, para in net.named_parameters():
            if 'inbs' in name:
                para.requires_grad = True
            elif 'enhance' in name:
                para.requires_grad = True


    optim = torch.optim.Adam(filter(lambda x:x.requires_grad, net.parameters()), lr=lr, betas=c.betas, eps=1e-6, weight_decay=c.weight_decay)
    net.cuda()
    init_model(net)
    weight_scheduler = torch.optim.lr_scheduler.StepLR(optim, c.weight_step, gamma=c.gamma)

    if load_path != '':
        net, optim = load(net, optim, load_path, load_opt)
        print(f'load from {load_path}')
    return net, optim, weight_scheduler



def main(attack_method, step, load_path='', start_epoch=0, end_epoch = 1600, lam=(1.0, 1.0)):
    warnings.filterwarnings("ignore")
    if step == 0:
        expinfo = f'{attack_method}_hinet_pretrain'
    elif step == 1:
        expinfo = f'{attack_method}_enhance_pretrain'
    elif step == 2:
        expinfo = f'{attack_method}_enhance_finetune'


    if load_path == '':
        load_opt = False
        if step == 1:
            load_path = f'final_state/{attack_method}_hinet_pretrain.pt'
        elif step == 2:
            load_path = f'final_state/{attack_method}_enhance_pretrain.pt'
    else:
        load_opt = True


    net, optim, weight_scheduler = model_init(step=step, load_path=load_path, load_opt=load_opt)

    visualizer = viz.Visualizer(c.loss_names)
    train(net, step, optim, weight_scheduler, attack_method, start_epoch, end_epoch, visualizer, expinfo=expinfo, lam=lam)
    train_epoch(net, step=step, attack_method=attack_method, mode='test')
    calculate_PSNR_SSIM.main(f'{expinfo}')


if __name__ == '__main__':
    attack_method = 'gaussian10'
    lambda_c = 1.0
    lambda_s = 1.0
    lam = (lambda_c, lambda_s)
    for step in range(3):
        main(attack_method, step, start_epoch=0, end_epoch=1600, lam=lam)
