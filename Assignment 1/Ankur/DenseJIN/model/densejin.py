"""DenseJIN: Dense Depth Image Steganography Model.

End-to-end architecture combining:
    - DWT / IDWT (Haar wavelet transform)
    - NIUM (Noninvertible U-Net Module) — embedding only
    - DIM (Dense Invertible Module)
    - CSM (Channel Squeeze Module)

Paper: "DenseJIN: Dense Depth Image Steganography Model With Joint
Invertible and Noninvertible Mechanisms"
"""
import torch
from torch import nn
from .dwt import HaarDWT, HaarIDWT
from .nium import NIUM
from .dense_invertible_module import DenseInvertibleModule
from .channel_squeeze import ChannelSqueeze


class DenseJIN(nn.Module):
    """DenseJIN steganography model.

    Forward embedding pipeline:
        cover, secret → DWT → NIUM + DIM → CSM → IDWT → stego

    Extraction pipeline (NIUM not used):
        stego → DWT → channel-copy with auxiliary → DIM inverse → IDWT → recovered_secret
    """

    def __init__(self, image_channels=3, num_blocks=8, dense_growth=32,
                 dense_layers=4, nium_base=32, clamp=1.0, debug_shapes=False):
        super().__init__()
        self.wavelet_channels = image_channels * 4  # 12 for RGB
        self.num_blocks = num_blocks
        self.debug_shapes = debug_shapes

        self.dwt = HaarDWT()
        self.idwt = HaarIDWT()

        # NIUM: input = cat(cover_wavelet, secret_wavelet) = 2*wavelet_channels
        #        output = 2*wavelet_channels (split into cover/secret NIUM features)
        self.nium = NIUM(
            self.wavelet_channels * 2,
            self.wavelet_channels * 2,
            nium_base
        )

        # DIM: operates on wavelet_channels per branch
        self.dim = DenseInvertibleModule(
            self.wavelet_channels, num_blocks,
            dense_growth, dense_layers, clamp
        )

        # CSM: squeezes 2*num_blocks*wavelet_channels → 2*wavelet_channels
        self.csm = ChannelSqueeze(self.wavelet_channels, num_blocks)

    def _validate(self, x, name="input", needs_secret=False, secret=None):
        """Validate input tensor dimensions."""
        if x.ndim != 4 or x.shape[1] * 4 != self.wavelet_channels:
            raise ValueError(
                f"Expected {name} [B, {self.wavelet_channels // 4}, H, W], "
                f"got {tuple(x.shape)}"
            )
        if x.shape[-2] % 32 or x.shape[-1] % 32:
            raise ValueError(
                "DenseJIN needs H and W divisible by 32."
            )
        if needs_secret and secret is not None and secret.shape != x.shape:
            raise ValueError(
                "Cover and secret must have identical shapes."
            )

    def embed(self, cover: torch.Tensor, secret: torch.Tensor,
              return_intermediates=False):
        """Embed secret into cover image.

        Args:
            cover: [B, 3, H, W] cover image, values in [0, 1]
            secret: [B, 3, H, W] secret image, values in [0, 1]
            return_intermediates: if True, return dict with all intermediates

        Returns:
            stego image [B, 3, H, W] or dict of intermediates
        """
        self._validate(cover, "cover", needs_secret=True, secret=secret)

        # DWT: [B, 3, H, W] → [B, 12, H/2, W/2]
        cw = self.dwt(cover)
        sw = self.dwt(secret)

        if self.debug_shapes:
            print(f"[embed] cover_wavelet: {cw.shape}")
            print(f"[embed] secret_wavelet: {sw.shape}")

        # NIUM: [B, 24, H/2, W/2] → [B, 24, H/2, W/2]
        nium_input = torch.cat([cw, sw], dim=1)
        nium_out = self.nium(nium_input)

        if self.debug_shapes:
            print(f"[embed] nium_input: {nium_input.shape}")
            print(f"[embed] nium_output: {nium_out.shape}")

        # DIM: cover_w + secret_w + nium → [B, 2*n*12, H/2, W/2]
        dim_output = self.dim(cw, sw, nium_out)

        if self.debug_shapes:
            print(f"[embed] dim_output: {dim_output.shape}")

        # CSM: [B, 2*n*12, H/2, W/2] → [B, 24, H/2, W/2]
        squeezed = self.csm(dim_output)

        if self.debug_shapes:
            print(f"[embed] csm_output: {squeezed.shape}")

        # Split into stego wavelet and discarded information
        stego_wavelet, discarded = squeezed.chunk(2, dim=1)

        if self.debug_shapes:
            print(f"[embed] stego_wavelet: {stego_wavelet.shape}")
            print(f"[embed] discarded: {discarded.shape}")

        # IDWT: [B, 12, H/2, W/2] → [B, 3, H, W]
        stego = self.idwt(stego_wavelet)

        if self.debug_shapes:
            print(f"[embed] stego: {stego.shape}")

        if return_intermediates:
            return {
                "stego": stego,
                "cover_wavelet": cw,
                "secret_wavelet": sw,
                "nium": nium_out,
                "dim_output": dim_output,
                "squeezed": squeezed,
                "stego_wavelet": stego_wavelet,
                "discarded": discarded,
            }
        return stego

    def extract(self, stego: torch.Tensor,
                auxiliary: torch.Tensor = None,
                return_intermediates=False):
        """Extract secret from stego image.

        Args:
            stego: [B, 3, H, W] stego image
            auxiliary: [B, 12, H/2, W/2] optional auxiliary Gaussian variable.
                       If None, sampled from N(0,1).
            return_intermediates: if True, return dict with all intermediates

        Returns:
            recovered_secret [B, 3, H, W] or dict of intermediates

        Note: NIUM is NOT called during extraction.
        """
        self._validate(stego, "stego")

        # DWT: [B, 3, H, W] → [B, 12, H/2, W/2]
        stego_w = self.dwt(stego)

        # Gaussian auxiliary variable (replaces discarded information)
        if auxiliary is None:
            z = torch.randn_like(stego_w)
        else:
            z = auxiliary

        if z.shape != stego_w.shape:
            raise ValueError(
                f"Auxiliary must be {tuple(stego_w.shape)}, got {tuple(z.shape)}"
            )

        if self.debug_shapes:
            print(f"[extract] stego_wavelet: {stego_w.shape}")
            print(f"[extract] auxiliary: {z.shape}")

        # Channel copy: [B, 12, H/2, W/2] × 2 → [B, 2*n*12, H/2, W/2]
        copied = self.csm.copy(stego_w, z)

        if self.debug_shapes:
            print(f"[extract] copied: {copied.shape}")

        # DIM inverse: [B, 2*n*12, H/2, W/2] → (cover_w, secret_w) each [B, 12, H/2, W/2]
        recovered_cover_w, recovered_secret_w = self.dim.inverse(copied)

        if self.debug_shapes:
            print(f"[extract] recovered_cover_w: {recovered_cover_w.shape}")
            print(f"[extract] recovered_secret_w: {recovered_secret_w.shape}")

        # IDWT: [B, 12, H/2, W/2] → [B, 3, H, W]
        recovered_secret = self.idwt(recovered_secret_w)
        recovered_cover = self.idwt(recovered_cover_w)

        if self.debug_shapes:
            print(f"[extract] recovered_secret: {recovered_secret.shape}")
            print(f"[extract] recovered_cover: {recovered_cover.shape}")

        if return_intermediates:
            return {
                "recovered_secret": recovered_secret,
                "recovered_cover": recovered_cover,
                "stego_wavelet": stego_w,
                "auxiliary": z,
                "copied": copied,
                "recovered_cover_wavelet": recovered_cover_w,
                "recovered_secret_wavelet": recovered_secret_w,
            }
        return recovered_secret

    def forward(self, cover, secret, auxiliary=None,
                return_intermediates=False):
        """Full forward pass: embed then extract.

        Used during training where both stego and recovered_secret are needed.
        """
        embedded = self.embed(cover, secret, return_intermediates=True)
        extracted = self.extract(
            embedded["stego"], auxiliary, return_intermediates=True
        )
        result = {}
        result.update(embedded)
        result.update(extracted)

        if return_intermediates:
            return result
        return {
            "stego": result["stego"],
            "recovered_secret": result["recovered_secret"],
            "recovered_cover": result["recovered_cover"],
        }
