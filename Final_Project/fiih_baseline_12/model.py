"""FIIH: Fully Invertible Image Hiding (Huang, Huo, Gan, He; arXiv 2407.17155).

Only the SECRET image goes through the invertible network (the cover is not an input):

    hide:    secret --DWT--> 12ch --split 6+6--> N invertible blocks --concat--> IWT --> S_e
    stego  = cover - S_e                                   (paper eq. 4/5, "method 1")
    reveal:  S_e = cover - stego --DWT--> split --> N inverse blocks --> IWT --> secret

so the receiver needs the cover image (the paper assumes a shared cover database).

Invertible block (paper eqs. 9-10, HiNet-style coupling):
    u1' = u1 + phi(u2)
    u2' = u2 * exp(sigma(rho(u1'))) + theta(u1')
Exact inverse:
    u2  = (u2' - theta(u1')) / exp(sigma(rho(u1')))
    u1  = u1' - phi(u2)
NOTE: the paper's printed eqs. 11-12 write phi(u2^{i+1}) and theta(u1^i), which is a typo; those
would not invert eqs. 9-10. The correct inverse above is what is implemented and tested.

Endsem additions (all off by default, configured in config.yaml):
    attn   = "cbam" (A1) | "triplet" (A10)  attention on the dense features inside phi/rho/theta
    swin   = True (B1)                       Swin transformer pair inside phi/rho/theta
    enhance= True (D1)                       PRIS pre-/post-enhancement on the receiver side
    bf16   = True                            subnets run in bfloat16; coupling maths stays fp32
"""
import torch
import torch.nn as nn

from config import get_config
from distortions import field_fill
from modules import ATTENTIONS, Enhancer, Gated, SwinBlock
from wavelet import dwt, iwt


class DenseBlock(nn.Module):
    """Dense coupling subnet (5 convs by default, as in HiNet / SteganoGAN). Last conv is
    zero-initialised so every coupling block starts as the identity.

    Optional add-ons (gated, identity at start):
      swin: Swin pair on the last dense feature map (gc channels)
      attn: attention on the concatenated features right before the last conv
    All widths, kernel sizes, activations and init settings come from config.yaml.
    """

    def __init__(self, c_in: int, c_out: int, gc=None, attn=None, swin=None,
                 swin_heads=None, swin_window=None):
        super().__init__()
        cfg = get_config().model
        d = cfg.dense
        gc = d.growth_channels if gc is None else gc
        attn = cfg.attention if attn is None else attn
        swin = cfg.swin if swin is None else swin
        n = d.num_convs
        k, s, p = d.kernel_size, d.stride, d.padding

        for i in range(n - 1):
            setattr(self, f"c{i + 1}", nn.Conv2d(c_in + i * gc, gc, k, s, p))
        setattr(self, f"c{n}", nn.Conv2d(c_in + (n - 1) * gc, c_out, k, s, p))

        slope = d.negative_slope
        self.act = nn.LeakyReLU(slope) if d.activation == "leaky_relu" else nn.ReLU(inplace=True)
        init = d.init
        for i in range(1, n):
            m = getattr(self, f"c{i}")
            if init.scheme == "kaiming_uniform":
                nn.init.kaiming_uniform_(m.weight, a=init.a, mode=init.mode)
            else:
                nn.init.kaiming_normal_(m.weight, a=init.a, mode=init.mode)
            m.weight.data *= init.gain
            nn.init.zeros_(m.bias)
        last = getattr(self, f"c{n}")
        if init.zero_init_last:
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

        self.n_convs = n
        heads = cfg.swin.heads if swin_heads is None else swin_heads
        ws = cfg.swin.window_size if swin_window is None else swin_window
        self.swin = Gated(SwinBlock(gc, heads, ws)) if swin else None
        self.attn = Gated(ATTENTIONS[attn](c_in + (n - 1) * gc)) if attn != "none" else None

    def forward(self, x):
        feats = [x]
        for i in range(1, self.n_convs):
            feats.append(self.act(getattr(self, f"c{i}")(torch.cat(feats, 1))))
        if self.swin is not None:
            feats[-1] = self.swin(feats[-1])
        f = torch.cat(feats, 1)
        if self.attn is not None:
            f = self.attn(f)
        return getattr(self, f"c{self.n_convs}")(f)


class InvBlock(nn.Module):
    def __init__(self, c1=None, c2=None, clamp=None, bf16=None, **sub):
        super().__init__()
        cfg = get_config().model
        half = cfg.channels_per_half
        c1 = half if c1 is None else c1
        c2 = half if c2 is None else c2
        self.phi = DenseBlock(c2, c1, **sub)
        self.rho = DenseBlock(c1, c2, **sub)
        self.theta = DenseBlock(c1, c2, **sub)
        self.clamp = cfg.clamp if clamp is None else clamp
        self.bf16 = get_config().runtime.mixed_precision.enabled if bf16 is None else bf16

    def _sub(self, net, x):
        """Run a subnet, in bf16 if asked; the result is returned in fp32 so the coupling
        arithmetic (add, multiply, exp, divide) stays exact enough to invert."""
        mp = get_config().runtime.mixed_precision
        if self.bf16 and x.is_cuda:
            with torch.autocast("cuda", dtype=getattr(torch, mp.dtype)):
                return net(x).float()
        return net(x)

    def _scale(self, s):  # "sigma": sigmoid multiplied by a constant, centred so s=0 -> scale 1
        return torch.exp(self.clamp * 2 * (torch.sigmoid(s) - 0.5))

    def forward(self, u1, u2):
        u1 = u1 + self._sub(self.phi, u2)
        u2 = u2 * self._scale(self._sub(self.rho, u1)) + self._sub(self.theta, u1)
        return u1, u2

    def inverse(self, u1, u2):
        u2 = (u2 - self._sub(self.theta, u1)) / self._scale(self._sub(self.rho, u1))
        u1 = u1 - self._sub(self.phi, u2)
        return u1, u2


class FIIH(nn.Module):
    def __init__(self, n_blocks=None, clamp=None, sign=None, attn=None,
                 swin=None, enhance=None, bf16=None):
        super().__init__()
        cfg = get_config().model
        n_blocks = cfg.blocks if n_blocks is None else n_blocks
        clamp = cfg.clamp if clamp is None else clamp
        sign = cfg.sign if sign is None else sign
        attn = cfg.attention if attn is None else attn
        swin = cfg.swin if swin is None else swin
        enhance = cfg.enhance if enhance is None else enhance
        bf16 = get_config().runtime.mixed_precision.enabled if bf16 is None else bf16
        assert sign in ("minus", "plus")
        assert attn == "none" or attn in ATTENTIONS, f"unknown attention {attn}"
        self.sign = sign  # "minus": stego = cover - S_e (FIIH); "plus": cover + S_e (FIIH+)
        self.blocks = nn.ModuleList([
            InvBlock(c1=cfg.channels_per_half, c2=cfg.channels_per_half, clamp=clamp, bf16=bf16,
                     attn=attn, swin=swin) for _ in range(n_blocks)
        ])
        # D1 (PRIS): receiver-side enhancers, outside the invertible core
        self.pre = Enhancer() if enhance else None
        self.post = Enhancer() if enhance else None

    # ---- sender ----
    def hide(self, secret: torch.Tensor) -> torch.Tensor:
        z = dwt(secret)
        half = get_config().model.channels_per_half
        u1, u2 = z[:, :half], z[:, half:]
        for blk in self.blocks:
            u1, u2 = blk(u1, u2)
        return iwt(torch.cat([u1, u2], 1))

    def make_stego(self, cover, s_e):
        return cover - s_e if self.sign == "minus" else cover + s_e

    # ---- receiver ----
    def residual(self, cover, stego):
        return cover - stego if self.sign == "minus" else stego - cover

    def receive_residual(self, cover, received, mask=None, fill_iters=None):
        """S_e as the receiver sees it. After dropout, dropped positions are filled from the
        average of their kept neighbours (paper's 9-field pixel filling)."""
        cfg = get_config().model.fill
        fill_iters = cfg.iterations if fill_iters is None else fill_iters
        resid = self.residual(cover, received)
        if mask is not None:
            resid = field_fill(resid * mask, mask, k=cfg.kernel_size, iters=fill_iters)
        return resid

    def reveal_core(self, s_e: torch.Tensor) -> torch.Tensor:
        """The exact inverse of hide (no enhancers)."""
        z = dwt(s_e)
        half = get_config().model.channels_per_half
        u1, u2 = z[:, :half], z[:, half:]
        for blk in reversed(self.blocks):
            u1, u2 = blk.inverse(u1, u2)
        return iwt(torch.cat([u1, u2], 1))

    def reveal(self, s_e: torch.Tensor) -> torch.Tensor:
        if self.pre is not None:
            s_e = self.pre(s_e)
        rec = self.reveal_core(s_e)
        if self.post is not None:
            rec = self.post(rec)
        return rec

    def enhancer_parameters(self):
        return [p for m in (self.pre, self.post) if m is not None for p in m.parameters()]

    def forward(self, cover, secret):
        s_e = self.hide(secret)
        stego = self.make_stego(cover, s_e)
        return stego, self.reveal(self.residual(cover, stego))


def build_model(a: dict) -> FIIH:
    """Build FIIH from checkpoint args; missing (old) keys fall back to config.yaml."""
    cfg = get_config().model
    return FIIH(a.get("blocks", cfg.blocks), clamp=a.get("clamp", cfg.clamp),
                sign=a.get("sign", cfg.sign), attn=a.get("attn", cfg.attention),
                swin=a.get("swin", cfg.swin), enhance=a.get("enhance", cfg.enhance),
                bf16=a.get("bf16", get_config().runtime.mixed_precision.enabled))
