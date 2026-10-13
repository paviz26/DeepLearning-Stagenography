import torch
import torch.nn as nn


# -------------------------------------------------------------------
# Residual convolutional decoder retained under its original INN name.
# It estimates the secret from a stego image; its additive residual blocks
# do not mathematically guarantee an inverse.
# -------------------------------------------------------------------
class InvertibleBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # Additive residual refinement does not guarantee invertibility.
        return x + self.net(x)


class INNDecoder(nn.Module):

    def __init__(self, input_channels=3, feature_channels=64, num_blocks=4):
        super().__init__()
        self.input_proj = nn.Conv2d(input_channels, feature_channels, kernel_size=3, padding=1, bias=False)
        self.blocks = nn.Sequential(*[InvertibleBlock(feature_channels) for _ in range(num_blocks)])
        self.output = nn.Sequential(
            nn.Conv2d(feature_channels, feature_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_channels, input_channels, kernel_size=1),
        )

    def forward(self, x):
        x = self.input_proj(x)
        x = self.blocks(x)
        x = self.output(x)
        return torch.tanh(x)
