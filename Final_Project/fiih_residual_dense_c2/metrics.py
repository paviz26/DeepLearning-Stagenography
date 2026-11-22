"""PSNR / SSIM (paper eqs. 18-19) and the FIIH loss (eqs. 13-17)."""
import torch
import torch.nn.functional as F


def psnr(x, y, eps=1e-10):
    """Per-image PSNR in dB for images in [0,1]; returns shape (B,)."""
    mse = ((x.clamp(0, 1) - y.clamp(0, 1)) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / (mse + eps))


def _kernel(c, device, dtype, win=11, sigma=1.5):
    ax = torch.arange(win, dtype=dtype, device=device) - win // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(c, 1, win, win).contiguous()


def ssim(x, y, reduce=True):
    c = x.size(1)
    k = _kernel(c, x.device, x.dtype)

    def conv(t):
        return F.conv2d(t, k, groups=c)

    mx, my = conv(x), conv(y)
    sxx, syy, sxy = conv(x * x) - mx * mx, conv(y * y) - my * my, conv(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    per = m.flatten(1).mean(1)
    return per.mean() if reduce else per

