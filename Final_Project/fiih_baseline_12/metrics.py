"""PSNR / SSIM (paper eqs. 18-19) and the FIIH loss (eqs. 13-17).

All defaults come from config.yaml (metrics / training.loss_weights).
"""
import torch
import torch.nn.functional as F

from config import get_config


def psnr(x, y, eps=None, clamp_min=None, clamp_max=None):
    """Per-image PSNR in dB for images in [0,1]; returns shape (B,)."""
    c = get_config().metrics.psnr
    eps = c.eps if eps is None else eps
    lo = c.clamp_min if clamp_min is None else clamp_min
    hi = c.clamp_max if clamp_max is None else clamp_max
    mse = ((x.clamp(lo, hi) - y.clamp(lo, hi)) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / (mse + eps))


def _kernel(c, device, dtype, win=None, sigma=None):
    m = get_config().metrics.ssim
    win = m.window_size if win is None else win
    sigma = m.sigma if sigma is None else sigma
    ax = torch.arange(win, dtype=dtype, device=device) - win // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(c, 1, win, win).contiguous()


def ssim(x, y, reduce=None, k1=None, k2=None):
    m = get_config().metrics.ssim
    reduce = m.reduce if reduce is None else reduce
    k1 = m.k1 if k1 is None else k1
    k2 = m.k2 if k2 is None else k2
    c = x.size(1)
    k = _kernel(c, x.device, x.dtype)

    def conv(t):
        return F.conv2d(t, k, groups=c)

    mx, my = conv(x), conv(y)
    sxx, syy, sxy = conv(x * x) - mx * mx, conv(y * y) - my * my, conv(x * y) - mx * my
    k1, k2 = k1 ** 2, k2 ** 2
    s = ((2 * mx * my + k1) * (2 * sxy + k2)) / ((mx * mx + my * my + k1) * (sxx + syy + k2))
    per = s.flatten(1).mean(1)
    return per.mean() if reduce else per


def fiih_loss(cover, stego, secret, rec, lam=None):
    """L = l1*MSE(stego,cover) + l2*(1-SSIM(stego,cover)) + l3*MSE(rec,secret) + l4*(1-SSIM(rec,secret)).
    (The paper's eq. 15 prints MSE(Secret, Cover); it means MSE(Secret, Recovery).)"""
    lam = tuple(get_config().training.loss_weights) if lam is None else lam
    l1 = F.mse_loss(stego, cover)
    l2 = 1 - ssim(stego, cover)
    l3 = F.mse_loss(rec, secret)
    l4 = 1 - ssim(rec, secret)
    total = lam[0] * l1 + lam[1] * l2 + lam[2] * l3 + lam[3] * l4
    return total, (l1.item(), l2.item(), l3.item(), l4.item())
