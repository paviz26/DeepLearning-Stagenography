import torch
import torch.nn as nn

from .cspnet import CSPNetEncoder
from .mamba import MambaFeatureMapper
from .inn import INNDecoder


# Main hybrid steganography model.
# The network has three main stages:
# 1. Encode cover + secret jointly
# 2. Mix features with Mamba-inspired block
# 3. Generate stego image and recover secret from it
class HybridSteganography(nn.Module):

    def __init__(
        self,
        config=None
    ):

        super().__init__()

        # All model hyperparameters are read from config.yaml.
        model_config = {}

        if config is not None:
            model_config = config.get("model", {})

        # Base number of feature channels used throughout the network.
        base_channels = model_config.get("base_channels", 64)

        # Number of Mamba-like feature mixing blocks.
        mamba_blocks = model_config.get("mamba", {}).get(
            "num_blocks",
            model_config.get("mamba_blocks", 2)
        )

        # Spatial reduction factor used by the Mamba-style mapper.
        mamba_reduction = model_config.get("mamba", {}).get(
            "spatial_reduction", 1
        )

        # Number of invertible coupling layers in the decoder.
        inn_blocks = model_config.get("inn", {}).get(
            "num_coupling_blocks",
            model_config.get("inn_blocks", 4)
        )

        # ----------------------------------------------------
        # Stage 1: CSPNet encoder for cover-secret fusion
        # ----------------------------------------------------
        # The input is concatenation of cover and secret images,
        # so each sample has 6 channels: RGB + RGB.
        self.encoder = CSPNetEncoder(
            input_channels=6,
            base_channels=base_channels,
            output_channels=base_channels
        )

        # ----------------------------------------------------
        # Stage 2: Mamba-inspired feature mapper
        # ----------------------------------------------------
        # This block refines the combined feature map before the stego image is created.
        self.mamba = MambaFeatureMapper(
            channels=base_channels,
            num_blocks=mamba_blocks,
            spatial_reduction=mamba_reduction,
        )

        # ----------------------------------------------------
        # Stage 3A: Stego image generation head
        # ----------------------------------------------------
        # The stego generator converts the fused feature map into a 3-channel RGB image.
        self.stego_head = nn.Sequential(
            # First 3x3 convolution reduces the channel count and learns local patterns.
            nn.Conv2d(
                base_channels,
                32,
                kernel_size=3,
                padding=1
            ),
            # ReLU introduces non-linearity inside the generator.
            nn.ReLU(inplace=True),

            # Final 3x3 convolution produces the 3-channel output image.
            nn.Conv2d(
                32,
                3,
                kernel_size=3,
                padding=1
            ),

            # Sigmoid keeps the output values in the range [0, 1],
            # which is appropriate for image pixel intensities.
            nn.Sigmoid()
        )

        # ----------------------------------------------------
        # Stage 3B: Secret extraction decoder
        # ----------------------------------------------------
        # The decoder tries to recover the secret from either the clean stego image
        # or from an attacked version of the stego image.
        self.decoder = INNDecoder(
            input_channels=3,
            feature_channels=base_channels,
            num_blocks=inn_blocks
        )

    def forward(
        self,
        cover,
        secret,
        attacked_stego=None
    ):

        # ----------------------------------------------------
        # 1. Encode cover + secret together
        # ----------------------------------------------------
        features = self.encoder(
            cover,
            secret
        )

        # ----------------------------------------------------
        # 2. Feature mixing via Mamba-inspired block
        # ----------------------------------------------------
        features = self.mamba(
            features
        )

        # ----------------------------------------------------
        # 3. Generate stego image from the mixed features
        # ----------------------------------------------------
        stego = self.stego_head(
            features
        )

        # ----------------------------------------------------
        # 4. Decide which image to decode from
        # ----------------------------------------------------
        # If no attack is supplied, decode from the clean stego image.
        # Otherwise decode from the attacked stego image to measure robustness.
        if attacked_stego is None:
            decoder_input = stego
        else:
            decoder_input = attacked_stego

        # ----------------------------------------------------
        # 5. Reconstruct the secret image
        # ----------------------------------------------------
        recovered_secret = self.decoder(
            decoder_input
        )

        # The returned dictionary is used by the loss function and training loop.
        return {
            "stego": stego,
            "recovered_secret": recovered_secret,
        }
