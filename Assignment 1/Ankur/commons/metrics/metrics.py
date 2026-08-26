import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def mse(x, y):
    return F.mse_loss(x, y).item()


@torch.no_grad()
def mae(x, y):
    return F.l1_loss(x, y).item()


@torch.no_grad()
def rmse(x, y):
    return math.sqrt(mse(x, y))


@torch.no_grad()
def psnr(x, y, max_val=1.0):
    value = F.mse_loss(x, y).clamp_min(1e-12)
    return float(10.0 * torch.log10((max_val ** 2) / value).item())


def _ssim_per_channel(x, y, window_size=11, sigma=1.5, data_range=1.0):
    # Model outputs may be float16 when called under CUDA autocast, while
    # metric kernels/windows are built in float32.  SSIM is a logging metric,
    # so calculate it in float32 for consistent and stable results.
    x, y = x.float(), y.float()
    channels = x.shape[1]
    coords = torch.arange(window_size, device=x.device, dtype=x.dtype) - (window_size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = torch.outer(g, g).view(1, 1, window_size, window_size)
    window = window.repeat(channels, 1, 1, 1)
    mu_x = F.conv2d(x, window, padding=window_size//2, groups=channels)
    mu_y = F.conv2d(y, window, padding=window_size//2, groups=channels)
    mu_x2, mu_y2, mu_xy = mu_x**2, mu_y**2, mu_x*mu_y
    sigma_x2 = F.conv2d(x*x, window, padding=window_size//2, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(y*y, window, padding=window_size//2, groups=channels) - mu_y2
    sigma_xy = F.conv2d(x*y, window, padding=window_size//2, groups=channels) - mu_xy
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim = ((2*mu_xy + c1) * (2*sigma_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2) + 1e-12)
    return ssim.mean()


@torch.no_grad()
def ssim(x, y):
    return float(_ssim_per_channel(x, y).item())


@torch.no_grad()
def batch_metrics(target, prediction):
    return {
        "mse": mse(target, prediction),
        "mae": mae(target, prediction),
        "rmse": rmse(target, prediction),
        "psnr": psnr(target, prediction),
        "ssim": ssim(target, prediction),
    }
