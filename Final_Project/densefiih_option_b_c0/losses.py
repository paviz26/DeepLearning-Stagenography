import torch
import torch.nn.functional as F


def global_ssim_loss(x, y, c1=0.01**2, c2=0.03**2):
    # Stable global SSIM approximation; suitable as a lightweight training term.
    mu_x = F.avg_pool2d(x, 3, 1, 1)
    mu_y = F.avg_pool2d(y, 3, 1, 1)
    sigma_x = F.avg_pool2d(x * x, 3, 1, 1) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, 3, 1, 1) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return 1 - score.mean()


def compute_losses(cover, secret, stego, recovered, weights):
    cover_l1 = F.l1_loss(stego, cover)
    secret_l1 = F.l1_loss(recovered, secret)
    secret_ssim = global_ssim_loss(recovered, secret)
    # Placeholder auxiliary regulariser: discourages unnecessarily large residuals.
    auxiliary = (stego - cover).abs().mean()
    total = (
        weights.get("cover_l1", 1.0) * cover_l1
        + weights.get("secret_l1", 5.0) * secret_l1
        + weights.get("secret_ssim", 0.5) * secret_ssim
        + weights.get("auxiliary", 0.1) * auxiliary
    )
    return total, {
        "cover_l1": cover_l1.detach(),
        "secret_l1": secret_l1.detach(),
        "secret_ssim": secret_ssim.detach(),
        "auxiliary": auxiliary.detach(),
        "total": total.detach()
    }


@torch.no_grad()
def psnr(x, y):
    mse = torch.mean((x.float() - y.float()) ** 2, dim=(1, 2, 3)).clamp_min(1e-10)
    return (10.0 * torch.log10(1.0 / mse)).mean().item()
