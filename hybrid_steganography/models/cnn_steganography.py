import torch
import torch.nn as nn

from .cspnet import CSPBlock, ConvBlock
from .inn import INNDecoder


class ResidualCNNBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.activation = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, bias=False
        )

    def forward(self, x):
        return x + self.conv2(self.activation(self.conv1(x)))


class CNNSteganography(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        model_config = config.get("model", {}) if config is not None else {}
        base_channels = int(model_config.get("base_channels", 64))
        if base_channels != 64:
            raise ValueError("The CNN architecture requires exactly 64 base channels.")

        inn_config = model_config.get("inn", {})
        num_coupling_blocks = int(inn_config.get("num_coupling_blocks", 4))

        self.initial_conv = ConvBlock(
            6, 64, kernel_size=3, stride=1, padding=1
        )
        self.csp_blocks = nn.Sequential(*(CSPBlock(64) for _ in range(3)))
        self.residual_blocks = nn.Sequential(
            ResidualCNNBlock(64),
            ResidualCNNBlock(64),
        )
        self.stego_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.decoder = INNDecoder(
            input_channels=3,
            feature_channels=64,
            num_blocks=num_coupling_blocks,
        )

    def forward(self, cover, secret, attacked_stego=None):
        if cover.ndim != 4 or secret.ndim != 4:
            raise ValueError("Cover and secret must have shape [B, 3, H, W].")
        if cover.shape[1] != 3 or secret.shape[1] != 3:
            raise ValueError("Cover and secret must each have exactly 3 RGB channels.")
        if cover.shape != secret.shape:
            raise ValueError(
                f"Cover and secret tensor shapes must match; got "
                f"{tuple(cover.shape)} and {tuple(secret.shape)}."
            )

        features = torch.cat((cover, secret), dim=1)
        features = self.initial_conv(features)
        features = self.csp_blocks(features)
        features = self.residual_blocks(features)
        stego = self.stego_head(features)

        decoder_input = stego if attacked_stego is None else attacked_stego
        if decoder_input.shape != stego.shape:
            raise ValueError(
                f"Decoder input must match stego shape {tuple(stego.shape)}, "
                f"got {tuple(decoder_input.shape)}."
            )
        recovered_secret = self.decoder(decoder_input)
        return {"stego": stego, "recovered_secret": recovered_secret}
