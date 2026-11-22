import torch
import torch.nn.functional as F
from models.network import haar_dwt


def ssim_loss(x, y, window=7):
    mu_x = F.avg_pool2d(x, window, 1, window // 2)
    mu_y = F.avg_pool2d(y, window, 1, window // 2)
    sx = F.avg_pool2d(x*x, window, 1, window//2) - mu_x*mu_x
    sy = F.avg_pool2d(y*y, window, 1, window//2) - mu_y*mu_y
    sxy = F.avg_pool2d(x*y, window, 1, window//2) - mu_x*mu_y
    c1, c2 = 0.01**2, 0.03**2
    score = ((2*mu_x*mu_y+c1)*(2*sxy+c2)) / (
        (mu_x.square()+mu_y.square()+c1)*(sx+sy+c2)+1e-8
    )
    return 1 - score.mean()


def compute_losses(cover, secret, stego, recovered, clean_recovered, weights):
    cover_mse = F.mse_loss(stego, cover)
    cover_ssim = ssim_loss(stego, cover)
    secret_mse = F.mse_loss(recovered, secret)
    secret_ssim = ssim_loss(recovered, secret)
    low_frequency = F.l1_loss(haar_dwt(stego)[:, :3], haar_dwt(cover)[:, :3])
    inverse_consistency = F.l1_loss(clean_recovered, secret)

    total = (
        weights["cover_mse"] * cover_mse
        + weights["cover_ssim"] * cover_ssim
        + weights["secret_mse"] * secret_mse
        + weights["secret_ssim"] * secret_ssim
        + weights["low_frequency"] * low_frequency
        + weights["inverse_consistency"] * inverse_consistency
    )
    parts = {
        "cover_mse": cover_mse.detach(),
        "cover_ssim": cover_ssim.detach(),
        "secret_mse": secret_mse.detach(),
        "secret_ssim": secret_ssim.detach(),
        "low_frequency": low_frequency.detach(),
        "inverse_consistency": inverse_consistency.detach(),
        "total": total.detach()
    }
    return total, parts


@torch.no_grad()
def psnr(x, y):
    mse = ((x.float() - y.float()) ** 2).mean(dim=(1,2,3)).clamp_min(1e-12)
    return (10 * torch.log10(1.0 / mse)).mean().item()
