import csv
import os
from os.path import join

from scipy.ndimage import zoom
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import config as c

n_imgs = 4
n_plots = 2
figsize = (4,4)

METRIC_PLOTS = {
    'loss': ('Training and validation loss', 'loss'),
    'PSNR_C': ('Cover / stego PSNR (dB)', 'psnr_cover_stego'),
    'PSNR_S': ('Secret recovery PSNR (dB)', 'psnr_secret_recovery'),
}


def _image_array(tensor):
    return (tensor.detach().float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
            * 255).round().astype(np.uint8)


def save_samples(samples_dir, epoch, host, secret, stego, recovered, n_samples=4):
    """Save per-image PNGs and a four-panel comparison like DenseJIN."""
    epoch_dir = os.path.join(samples_dir, f'epoch_{epoch:05d}')
    os.makedirs(epoch_dir, exist_ok=True)
    labels = ('host', 'secret', 'stego', 'recovered_secret')
    for i in range(min(n_samples, host.shape[0])):
        arrays = [_image_array(t[i]) for t in (host, secret, stego, recovered)]
        for label, arr in zip(labels, arrays):
            Image.fromarray(arr).save(os.path.join(epoch_dir, f'sample_{i}_{label}.png'))
        h, w, _ = arrays[0].shape
        canvas = np.zeros((h, w * 4 + 30, 3), dtype=np.uint8)
        for j, arr in enumerate(arrays):
            canvas[:, j * (w + 10):j * (w + 10) + w] = arr
        Image.fromarray(canvas).save(os.path.join(epoch_dir, f'sample_{i}_comparison.png'))


def log_epoch(metrics_dir, plots_dir, row):
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    path = os.path.join(metrics_dir, 'metrics.csv')
    exists = os.path.isfile(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    epochs = [int(r['epoch']) for r in rows]
    for metric, (title, filename) in METRIC_PLOTS.items():
        plt.figure(figsize=(6, 4))
        for split in ('train', 'val'):
            key = f'{split}_{metric}'
            if key in rows[0]:
                plt.plot(epochs, [float(r[key]) for r in rows], marker='o', markersize=2, label=split)
        plt.xlabel('Epoch')
        plt.ylabel(title)
        plt.title(title)
        plt.grid(True, alpha=.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f'{filename}.png'), dpi=150)
        plt.close()

class Visualizer:
    def __init__(self, loss_labels):
            self.n_losses = len(loss_labels)
            self.loss_labels = loss_labels
            self.counter = 1

            header = 'Epoch'
            for l in loss_labels:
                header += '\t\t%s' % (l)

            self.config_str = ""
            self.config_str += "==="*30 + "\n"
            self.config_str += "Config options:\n\n"

            for v in dir(c):
                if v[0]=='_': continue
                s=eval('c.%s'%(v))
                self.config_str += "  {:25}\t{}\n".format(v,s)

            self.config_str += "==="*30 + "\n"

            print(self.config_str)
            print(header)

    def update_losses(self, losses, *args):
        print('\r', '    '*20, end='')
        line = '\r%.3i' % (self.counter)
        for l in losses:
            line += '\t\t%s' % (l)

        print(line)
        self.counter += 1

    def update_images(self, *img_list):
        w = img_list[0].shape[2]
        k = 0
        k_img = 0

        show_img = np.zeros((3, w*n_imgs, w*n_imgs), dtype=np.uint8)
        img_list_np = []
        for im in img_list:
            im_np = im
            img_list_np.append(np.clip((255. * im_np), 0, 255).astype(np.uint8))

        for i in range(n_imgs):
            for j in range(n_imgs):
                show_img[:, w*i:w*i+w, w*j:w*j+w] = img_list_np[k]

                k += 1
                if k >= len(img_list_np):
                    k = 0
                    k_img += 1

        plt.imsave(join(c.IMAGE_PATH, '%.4d.png' % self.counter), show_img.transpose(1,2,0))
        return zoom(show_img, (1., c.preview_upscale, c.preview_upscale), order=0)

    def update_hist(self, *args):
        pass

    def update_running(self, *args):
        pass




def show_loss(visualizer, losses, logscale=False):
    visualizer.update_losses(losses)

def show_hist(visualizer, data):
    visualizer.update_hist(data.data)

def signal_start(visualizer):
    visualizer.update_running(True)

def signal_stop(visualizer):
    visualizer.update_running(False)

def close(visualizer):
    visualizer.close()

