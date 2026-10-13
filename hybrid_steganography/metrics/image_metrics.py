import torch


# ------------------------------------------------------------
# Basic image metrics used by the evaluation pipeline.
# These metrics measure visual fidelity, secret recovery quality,
# and robustness under attack.
# ------------------------------------------------------------

def mse(a, b): # it is for knowing the mean square error between two images which
    # tells us how different they are. 
    # A lower MSE indicates that the images are more similar
    # while a higher MSE indicates greater dissimilarity.

    return torch.mean((a - b) ** 2)


def psnr(a, b, data_range=1.0): 
    # PSNR (Peak Signal-to-Noise Ratio) is a metric
    #  used to measure the quality of an image compared to a reference image.
    # It is expressed in decibels (dB) and is commonly used 
    # to assess the quality of compressed or reconstructed images.
    err = mse(a, b)
    if torch.isfinite(err) and err > 0:
        return 10.0 * torch.log10((data_range ** 2) / err)
    return torch.tensor(float("inf"), device=a.device)


def ncc(a, b):
    # NCC (Normalized Cross-Correlation) is a metric used to measure the similarity
    # between two images or signals. It quantifies how well one image matches another
    # by comparing their pixel intensities. NCC values range from -1 to 1,
    # where 1 indicates perfect positive correlation and -1 indicates perfect negative correlation.
    a_flat = a.reshape(a.shape[0], -1)
    b_flat = b.reshape(b.shape[0], -1)
    a_mean = a_flat.mean(dim=1, keepdim=True)
    b_mean = b_flat.mean(dim=1, keepdim=True)
    a_centered = a_flat - a_mean
    b_centered = b_flat - b_mean
    num = (a_centered * b_centered).sum(dim=1)
    den = torch.sqrt((a_centered ** 2).sum(dim=1) * (b_centered ** 2).sum(dim=1))
    return torch.where(den > 0, num / den, torch.zeros_like(num)).mean()


def ssim(a, b, data_range=1.0, kernel_size=11, sigma=1.5):
    # A lightweight SSIM approximation for image pairs.
    # This keeps the implementation dependency-free and matches the intended
    # evaluation logic without requiring skimage or torchmetrics.
    mu_x = torch.nn.functional.avg_pool2d(a, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    mu_y = torch.nn.functional.avg_pool2d(b, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    sigma_x2 = torch.nn.functional.avg_pool2d((a - mu_x) ** 2, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    sigma_y2 = torch.nn.functional.avg_pool2d((b - mu_y) ** 2, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    sigma_xy = torch.nn.functional.avg_pool2d((a - mu_x) * (b - mu_y), kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x2 + sigma_y2 + c2))
    return ssim_map.mean()


def compute_metrics(
    cover,
    stego,
    secret,
    recovered_secret,
    robust_recovered_secret=None,
):
    """Compute all key values needed by the evaluation stage."""

    cover_psnr = psnr(stego, cover)
    secret_psnr = psnr(recovered_secret, secret)
    ssim_value = ssim(stego, cover)
    ncc_value = ncc(recovered_secret, secret)

    if robust_recovered_secret is not None:
        robustness_value = psnr(robust_recovered_secret, secret)
    else:
        robustness_value = torch.tensor(0.0, device=cover.device)

    metrics = {
        "psnr": float(cover_psnr.item()),
        "ssim": float(ssim_value.item()),
        "ncc": float(ncc_value.item()),
        "secret_psnr": float(secret_psnr.item()),
        "robustness": float(robustness_value.item()),
    }

    return metrics
