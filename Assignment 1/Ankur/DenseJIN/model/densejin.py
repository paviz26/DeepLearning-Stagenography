import torch
from torch import nn
from .dwt import HaarDWT, HaarIDWT
from .nium import NIUM
from .dense_invertible_module import DenseInvertibleModule
from .channel_squeeze import ChannelSqueeze


class DenseJIN(nn.Module):
    def __init__(self, image_channels=3, num_blocks=8, dense_growth=32, dense_layers=4, nium_base=32, clamp=1.0,
                 debug_shapes=False):
        super().__init__()
        self.wavelet_channels = image_channels * 4
        self.debug_shapes = debug_shapes
        self.dwt, self.idwt = HaarDWT(), HaarIDWT()
        self.nium = NIUM(self.wavelet_channels * 2, self.wavelet_channels * 2, nium_base)
        self.dim = DenseInvertibleModule(self.wavelet_channels, num_blocks, dense_growth, dense_layers, clamp)
        self.csm = ChannelSqueeze(self.wavelet_channels, num_blocks)

    def _inputs(self, cover, secret=None):
        if cover.ndim != 4 or cover.shape[1] * 4 != self.wavelet_channels:
            raise ValueError(f"Expected cover [B,{self.wavelet_channels // 4},H,W], got {tuple(cover.shape)}")
        if cover.shape[-2] % 32 or cover.shape[-1] % 32: raise ValueError("DenseJIN needs H and W divisible by 32.")
        if secret is not None and secret.shape != cover.shape: raise ValueError(
            "Cover and secret must have identical shapes.")

    def embed(self, cover: torch.Tensor, secret: torch.Tensor, return_intermediates=False):
        self._inputs(cover, secret)
        cw, sw = self.dwt(cover), self.dwt(secret)
        nium = self.nium(torch.cat([cw, sw], dim=1))
        dim_output = self.dim(cw, sw, nium)
        squeezed = self.csm(dim_output)
        stego_wavelet, discarded = squeezed.chunk(2, dim=1)
        stego = self.idwt(stego_wavelet)
        out = {"stego": stego, "cover_wavelet": cw, "secret_wavelet": sw, "nium": nium, "dim_output": dim_output,
               "squeezed": squeezed, "discarded": discarded}
        return out if return_intermediates else stego

    def extract(self, stego: torch.Tensor, auxiliary: torch.Tensor | None = None, return_intermediates=False):
        self._inputs(stego)
        sw = self.dwt(stego)
        z = torch.randn_like(sw) if auxiliary is None else auxiliary
        if z.shape != sw.shape: raise ValueError(f"Auxiliary must be {tuple(sw.shape)}, got {tuple(z.shape)}")
        copied = self.csm.copy(sw, z)
        recovered_cover_w, recovered_secret_w = self.dim.inverse(copied)
        recovered_secret = self.idwt(recovered_secret_w)
        out = {"recovered_secret": recovered_secret, "recovered_cover": self.idwt(recovered_cover_w),
               "stego_wavelet": sw, "auxiliary": z, "copied": copied}
        return out if return_intermediates else recovered_secret

    def forward(self, cover, secret, auxiliary=None, return_intermediates=False):
        embedded = self.embed(cover, secret, True)
        extracted = self.extract(embedded["stego"], auxiliary, True)
        embedded.update(extracted)
        return embedded if return_intermediates else {k: embedded[k] for k in
                                                      ("stego", "recovered_secret", "recovered_cover")}
