import torch
import torch.nn as nn
from dct import DCT8x8
from .secret_encoder import SecretEncoder
from .embedding import DCTEmbeddingNetwork
from .unet import UNet

class DCTUNetSteganography(nn.Module):
    """End-to-end differentiable DCT embedding + U-Net recovery model."""
    def __init__(self, coefficients, base_channels=32, alpha=0.1):
        super().__init__()
        self.alpha = alpha
        self.dct = DCT8x8(coefficients)
        self.secret_encoder = SecretEncoder(3, base_channels)
        self.embedding = DCTEmbeddingNetwork(3, base_channels, base_channels)
        self.decoder = UNet(3, 3, base_channels)

    def embed(self, cover, secret):
        dct_cover, mask = self.dct(cover)
        secret_features = self.secret_encoder(secret)
        residual = self.embedding(dct_cover, secret_features, mask)
        dct_stego = dct_cover + self.alpha * residual
        stego = self.dct.idct(dct_stego).clamp(0.0, 1.0)
        return stego, dct_cover, dct_stego

    def recover(self, stego_or_attacked):
        return self.decoder(stego_or_attacked)

    def forward(self, cover, secret, decoder_input=None):
        stego, dct_cover, dct_stego = self.embed(cover, secret)
        decoder_input = stego if decoder_input is None else decoder_input
        recovered = self.recover(decoder_input)
        return {
            "stego": stego,
            "recovered": recovered,
            "dct_cover": dct_cover,
            "dct_stego": dct_stego,
        }
