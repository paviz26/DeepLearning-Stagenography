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
from util import gauss_noise, mse_loss, computePSNR, dwt, iwt
from distortions import DistortionPipeline
import torchvision
import os
import csv

# 网络参数数量

def load(net, optim, name, load_opt=True):
    state_dicts = torch.load(name)
    network_state_dict = {k: v for k, v in state_dicts['net'].items() if 'tmp_var' not in k}
    net.load_state_dict(network_state_dict)
    if load_opt == True:
        optim.load_state_dict(state_dicts['opt'])
    return net, optim


def embed_attack(net, input_img, distortion):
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
    # Same channel as DenseJIN: Gaussian noise -> mild blur -> 10% resize.
    # JPEG, rounding, and the legacy mixed attacks are disabled.
    attack_container = distortion.apply(container_img) if distortion is not None else container_img
    input_container = dwt(attack_container)

    return container_img, attack_container, output_z, output_container, input_container


def save_validation_samples(epoch, host, secret, container, extracted, batch_index):
    """Save named images and a side-by-side comparison for this validation batch."""
    epoch_dir = os.path.join(c.IMAGE_PATH, f'epoch_{epoch:05d}')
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

def train_epoch(net, step, optim=None, attack_method=None, i_epoch=None, writer=None, mode='train', lam=(1.0, 1.0), device='cuda', scaler=None):
    r_loss_list, g_loss_list, pre_loss_list, post_loss_list, psnr_c, psnr_s, total_loss_list = [], [], [], [], [], [], []
    distortion = DistortionPipeline(c.attack_config_dict()) if c.use_distortion_pipeline else None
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
            steg_img, attack_container, output_z, output_container, input_container = embed_attack(net, input_img, distortion)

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

        psnr_temp = computePSNR(extracted, secret)
        psnr_s.append(psnr_temp)
        psnr_temp_c = computePSNR(host, container)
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

    return {
        'loss': float(np.mean(total_loss_list)),
        'PSNR_C': float(np.mean(psnr_c)),
        'PSNR_S': float(np.mean(psnr_s)),
    }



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
        train_metrics = train_epoch(net, step, optim, attack_method, i_epoch, writer=writer, lam=lam, scaler=scaler)

        #################
        #     val:    #
        #################
        if i_epoch % c.val_freq == 0:
            with torch.no_grad():
                val_metrics = train_epoch(net, step, optim, attack_method, i_epoch, mode='val', writer=writer, lam=lam)
                val_loss = val_metrics['loss']

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                torch.save({'opt': optim.state_dict(), 'net': net.state_dict()},
                           c.MODEL_PATH + f'{expinfo}_best.pt')
            else:
                epochs_without_improvement += 1

        info = [np.round(train_metrics['loss'], 2), np.round(val_loss, 2), np.round(np.log10(optim.param_groups[0]['lr']), 2), attack_method]

        viz.show_loss(visualizer, info)

        if i_epoch % c.val_freq == 0:
            viz.log_epoch(os.path.join(c.RESULTS_PATH, 'metrics'),
                          os.path.join(c.RESULTS_PATH, 'plots'),
                          {'epoch': i_epoch,
                           **{f'train_{k}': v for k, v in train_metrics.items()},
                           **{f'val_{k}': v for k, v in val_metrics.items()}})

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
    test_metrics = train_epoch(net, attack_method=attack_method, mode='test', step=step)
    test_path = os.path.join(c.RESULTS_PATH, 'metrics', 'test_metrics.csv')
    os.makedirs(os.path.dirname(test_path), exist_ok=True)
    with open(test_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['split', *test_metrics.keys()])
        writer.writeheader()
        writer.writerow({'split': 'test', **test_metrics})



if __name__ == '__main__':
    attack_method = 'noise_blur_resize'
    lambda_c = 1.0
    lambda_s = 1.0
    lam = (lambda_c, lambda_s)
    for step in range(3):
        main(attack_method, step, start_epoch=0, end_epoch=1600, lam=lam)
