import torch
import torch.nn as nn


# -------------------------------------------------------------------
# This encoder is the fusion stage of the steganography pipeline.
# It combines the cover and secret images into one representation, then
# uses depthwise-style convolution blocks to extract shared features.
# Without this stage, the model would not learn how to embed the secret
# into the cover while preserving the visual structure of the cover.
# -------------------------------------------------------------------
class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            #if relu is not used, the model may not learn complex patterns 
            # and may have difficulty converging during training.
        )

    def forward(self, x):
        return self.block(x)


class CSPBlock(nn.Module):

    def __init__(self, channels, reduction=2):
        super().__init__()
        mid_channels = max(channels // reduction, 8)

        self.conv1 = ConvBlock(channels, mid_channels)
        self.conv2 = ConvBlock(mid_channels, channels)
        self.shortcut = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        return x + self.shortcut(residual)


class CSPNetEncoder(nn.Module):

    def __init__(self, input_channels=6, base_channels=64, output_channels=64):
        super().__init__()

        self.stem = ConvBlock(input_channels, base_channels)

        self.blocks = nn.Sequential(
            CSPBlock(base_channels),
            CSPBlock(base_channels),
            CSPBlock(base_channels),
        )# 3 blocks of CSPBlock are used to extract features from the input image.
        #Each block consists of two convolutional layers with a residual connection,
        #  allowing the network to learn complex representations while maintaining 
        # stability during training.

        self.out = nn.Conv2d(base_channels, output_channels, kernel_size=1, bias=False)

    def forward(self, cover, secret):
        # The cover and secret are concatenated to let the network learn
        # how they interact. This is the core steganography operation.
        fused = torch.cat([cover, secret], dim=1)
        x = self.stem(fused)
        x = self.blocks(x)
        return self.out(x)
