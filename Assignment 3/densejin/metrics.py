"""
metrics.py
===========
PSNR, SSIM, MAE, RMSE exactly as defined in Section IV-A-4 (Eq. 21-25).
Images are expected in [0, 1] range, shape (B, C, H, W), float tensors.
Pixel range used for PSNR follows the paper's formula (255^2 / MSE),
so tensors are rescaled to [0, 255] internally.
"""

import torch
import torch.nn.functional as F


def _to_255(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(0, 1) * 255.0


@torch.no_grad()
def mse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x, y = _to_255(x), _to_255(y)
    return F.mse_loss(x, y, reduction="mean")


@torch.no_grad()
def psnr(x: torch.Tensor, y: torch.Tensor) -> float:
    """Eq. (21)-(22)."""
    m = mse(x, y)
    if m.item() == 0:
        return 100.0
    return (10 * torch.log10((255.0 ** 2) / m)).item()


@torch.no_grad()
def mae(x: torch.Tensor, y: torch.Tensor) -> float:
    """Eq. (24)."""
    x, y = _to_255(x), _to_255(y)
    return F.l1_loss(x, y, reduction="mean").item()


@torch.no_grad()
def rmse(x: torch.Tensor, y: torch.Tensor) -> float:
    """Eq. (25)."""
    return torch.sqrt(mse(x, y)).item()


@torch.no_grad()
def ssim(x: torch.Tensor, y: torch.Tensor, window_size: int = 11,
          data_range: float = 1.0) -> float:
    """Eq. (23), windowed SSIM with a Gaussian kernel (standard
    Wang et al. 2004 formulation referenced by the paper [46])."""
    device, dtype = x.device, x.dtype
    channel = x.shape[1]

    sigma = 1.5
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    window_2d = g.t() @ g
    window = window_2d.expand(channel, 1, window_size, window_size).contiguous()

    pad = window_size // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=channel)
    mu_y = F.conv2d(y, window, padding=pad, groups=channel)

    mu_x_sq, mu_y_sq, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y

    sigma_x_sq = F.conv2d(x * x, window, padding=pad, groups=channel) - mu_x_sq
    sigma_y_sq = F.conv2d(y * y, window, padding=pad, groups=channel) - mu_y_sq
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=channel) - mu_xy

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / \
               ((mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2))

    return ssim_map.mean().item()


@torch.no_grad()
def compute_all_metrics(x: torch.Tensor, y: torch.Tensor) -> dict:
    """x, y in [0,1], shape (B,C,H,W). Returns a dict of scalar metrics
    averaged over the batch."""
    return {
        "psnr": psnr(x, y),
        "ssim": ssim(x, y),
        "mae": mae(x, y),
        "rmse": rmse(x, y),
    }
