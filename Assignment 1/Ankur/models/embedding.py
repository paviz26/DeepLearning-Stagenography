import torch
import torch.nn as nn

class DCTEmbeddingNetwork(nn.Module):
    """Predict a DCT residual from cover coefficients and secret features."""
    def __init__(self, cover_channels=3, secret_channels=32, base_channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cover_channels + secret_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, cover_channels, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, dct_cover, secret_features, mask):
        residual = self.net(torch.cat([dct_cover, secret_features], dim=1))
        # Expand the 8x8 mask over the complete image and keep embedding
        # restricted to the configured middle-frequency coefficients.
        H, W = dct_cover.shape[-2:]
        full_mask = mask.repeat(1, 1, H // 8, W // 8)
        return residual * full_mask
