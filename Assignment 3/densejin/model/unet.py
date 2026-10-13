"""
unet.py
========
Noninvertible Unet-based Module (NIUM), Section III-D / Fig. 4.

"The structure of the modified Unet ... consists of an encoder part and
a decoder part. The encoder part consists of 4 downsampling modules.
And each downsampling module consists of two 3x3 convolutions and a
2x2 max pooling operation. The decoder part consists of 4 upsampling
modules, each upsampling module includes a 2x2 transposed convolution,
a feature-concatenated operation and two 3x3 convolutions ... we set
the padding to 1 during the 3x3 convolution" (so spatial size is
preserved by every conv, exactly like the classic U-Net).

Input:  concatenation of the cover and secret DWT tensors -> (B, 2*C_sub, h, w)
Output: X_NIUM, with the same number of channels as the input, so that
        it can be fused (via the CSM) with the cover/secret branches
        before the last invertible block (Eq. 16, Eq. 9).
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """two 3x3 conv (pad=1) + LeakyReLU, matching Fig. 4's blue blocks."""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """DoubleConv followed by 2x2 max-pool (downsampling module)."""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = DoubleConv(in_c, out_c)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        skip = self.conv(x)
        down = self.pool(skip)
        return skip, down


class Up(nn.Module):
    """2x2 transposed conv + concat skip + DoubleConv (upsampling module)."""

    def __init__(self, in_c, skip_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, in_c // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_c // 2 + skip_c, out_c)

    def forward(self, x, skip):
        x = self.up(x)
        # In case of odd spatial sizes, center-crop the skip connection.
        if x.shape[-2:] != skip.shape[-2:]:
            dh = skip.shape[-2] - x.shape[-2]
            dw = skip.shape[-1] - x.shape[-1]
            skip = skip[:, :, dh // 2: dh // 2 + x.shape[-2],
                        dw // 2: dw // 2 + x.shape[-1]]
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class NIUM(nn.Module):
    """Modified U-Net: noninvertible cover/secret feature-fusion network."""

    def __init__(self, in_channels: int, base_channels: int = 64):
        super().__init__()
        c = base_channels

        self.down1 = Down(in_channels, c)
        self.down2 = Down(c, c * 2)
        self.down3 = Down(c * 2, c * 4)
        self.down4 = Down(c * 4, c * 8)

        self.bottleneck = DoubleConv(c * 8, c * 16)

        self.up4 = Up(c * 16, c * 8, c * 8)
        self.up3 = Up(c * 8, c * 4, c * 4)
        self.up2 = Up(c * 4, c * 2, c * 2)
        self.up1 = Up(c * 2, c, c)

        self.out_conv = nn.Conv2d(c, in_channels, kernel_size=1)

    def forward(self, x_cov: torch.Tensor, x_sec: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x_cov, x_sec], dim=1)

        s1, x = self.down1(x)
        s2, x = self.down2(x)
        s3, x = self.down3(x)
        s4, x = self.down4(x)

        x = self.bottleneck(x)

        x = self.up4(x, s4)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)

        return self.out_conv(x)
