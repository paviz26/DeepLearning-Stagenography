"""Add-on components for FIIH (endsem experiments).

    A1  CBAM            channel + spatial attention          (ESLIS [16] style; Woo et al. 2018)
    A10 TripletAttention cross-dimension attention            (Misra et al. 2021)
    B1  SwinBlock       W-MSA + SW-MSA transformer pair       (NiNet [22] CSB; Liu et al. 2021)
    D1  Enhancer        PRIS pre-/post-enhancement modules    (PRIS [13])

Every module enters the network through `Gated`, y = x + g * (m(x) - x) with g from
config.yaml (0 by default), so a model with any of these switched on is IDENTICAL to the
plain baseline when it starts. That lets each variant be fine-tuned from the same
baseline checkpoint (load with strict=False) and makes the comparison between
variants fair.

These modules sit inside the coupling subnets (phi, rho, theta) or outside the invertible core
(the enhancers), so FIIH stays exactly invertible whatever they compute.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import get_config


class Gated(nn.Module):
    """y = x + g * (m(x) - x), g starts at `model.gate_init` (identity by default)."""

    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m
        self.g = nn.Parameter(torch.full((1,), float(get_config().model.gate_init)))

    def forward(self, x):
        return x + self.g * (self.m(x) - x)


# ------------------------------------------------------------------ A1: CBAM
class CBAM(nn.Module):
    """Channel attention (avg + max pooled, shared MLP) then spatial attention."""

    def __init__(self, c: int, reduction=None, k=None):
        cfg = get_config().model.attention_modules.cbam
        reduction = cfg.reduction if reduction is None else reduction
        k = cfg.kernel_size if k is None else k
        super().__init__()
        hidden = max(cfg.min_hidden, c // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(c, hidden, 1), nn.ReLU(inplace=True), nn.Conv2d(hidden, c, 1))
        self.spatial = nn.Conv2d(2, 1, k, padding=k // 2)

    def forward(self, x):
        ca = torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return x * sa


# ------------------------------------------------------------------ A10: Triplet attention
class _ZPoolGate(nn.Module):
    """No BatchNorm here (the original paper has one): inside an invertible network the hiding and
    revealing passes must compute the same function, and BatchNorm's batch statistics would differ."""

    def __init__(self, k=None):
        k = get_config().model.attention_modules.triplet.kernel_size if k is None else k
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2)

    def forward(self, x):
        z = torch.cat([x.amax(1, keepdim=True), x.mean(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.conv(z))


class TripletAttention(nn.Module):
    """Three branches capture (C,H), (C,W) and (H,W) interactions by rotating the tensor."""

    def __init__(self, c: int = 0, k=None):
        super().__init__()
        self.cw, self.hc, self.hw = _ZPoolGate(k), _ZPoolGate(k), _ZPoolGate(k)
        self.divisor = float(get_config().model.attention_modules.triplet.num_branches)

    def forward(self, x):
        a = self.cw(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)   # attend over (C, W), pooled over H
        b = self.hc(x.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)   # attend over (H, C), pooled over W
        c = self.hw(x)                                           # attend over (H, W), pooled over C
        return (a + b + c) / self.divisor


ATTENTIONS = {"cbam": CBAM, "triplet": TripletAttention}


# ------------------------------------------------------------------ B1: Swin transformer block
def _windows(x, ws):  # (B,H,W,C) -> (B*nW, ws*ws, C)
    b, h, w, c = x.shape
    x = x.view(b, h // ws, ws, w // ws, ws, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, ws * ws, c)


def _unwindows(x, ws, b, h, w):  # inverse of _windows
    c = x.shape[-1]
    x = x.view(b, h // ws, w // ws, ws, ws, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, h, w, c)


class WindowAttention(nn.Module):
    """Multi-head self-attention inside ws x ws windows, with a learned relative position bias."""

    def __init__(self, dim: int, heads: int, ws: int):
        super().__init__()
        self.heads, self.ws = heads, ws
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.bias = nn.Parameter(torch.zeros(heads, (2 * ws - 1) ** 2))
        coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (ws - 1)
        self.register_buffer("rel_index", rel[..., 0] * (2 * ws - 1) + rel[..., 1], persistent=False)

    def forward(self, x, mask=None):  # x: (B*nW, N, C)
        bn, n, c = x.shape
        q, k, v = self.qkv(x).view(bn, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        bias = self.bias[:, self.rel_index]                       # (heads, N, N)
        if mask is not None:                                      # (nW, N, N) -> broadcast per window
            nw = mask.shape[0]
            bias = bias[None] + mask[:, None]                     # (nW, heads, N, N)
            bias = bias.repeat(bn // nw, 1, 1, 1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        return self.proj(out.transpose(1, 2).reshape(bn, n, c))


class _SwinLayer(nn.Module):
    def __init__(self, dim, heads, ws, shift, mlp_ratio=None):
        super().__init__()
        mlp_ratio = get_config().model.swin.mlp_ratio if mlp_ratio is None else mlp_ratio
        self.ws, self.shift = ws, shift
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads, ws)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def _mask(self, h, w, device):
        ws, s = self.ws, self.shift
        img = torch.zeros(1, h, w, 1, device=device)
        cnt = 0
        for hs in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
            for wsl in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                img[:, hs, wsl, :] = cnt
                cnt += 1
        win = _windows(img, ws).squeeze(-1)                       # (nW, N)
        m = win[:, None, :] - win[:, :, None]
        return m.masked_fill(m != 0, float("-inf")).masked_fill(m == 0, 0.0)

    def forward(self, x):  # (B,H,W,C), H and W multiples of ws
        b, h, w, c = x.shape
        y = self.n1(x)
        mask = None
        if self.shift:
            y = torch.roll(y, (-self.shift, -self.shift), (1, 2))
            mask = self._mask(h, w, x.device)
        y = _unwindows(self.attn(_windows(y, self.ws), mask), self.ws, b, h, w)
        if self.shift:
            y = torch.roll(y, (self.shift, self.shift), (1, 2))
        x = x + y
        return x + self.mlp(self.n2(x))


class SwinBlock(nn.Module):
    """A Swin pair (regular windows, then shifted windows) on a (B,C,H,W) map.
    Pads H and W up to a multiple of the window size and crops back."""

    def __init__(self, dim: int, heads=None, ws=None):
        cfg = get_config().model.swin
        heads = cfg.heads if heads is None else heads
        ws = cfg.window_size if ws is None else ws
        super().__init__()
        assert dim % heads == 0
        self.ws = ws
        self.l1 = _SwinLayer(dim, heads, ws, 0)
        self.l2 = _SwinLayer(dim, heads, ws, ws // cfg.shift_divisor)

    def forward(self, x):
        b, c, h, w = x.shape
        ws = self.ws
        ph, pw = (-h) % ws, (-w) % ws
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode=get_config().model.swin.padding_mode)
        y = x.permute(0, 2, 3, 1)
        y = self.l2(self.l1(y)).permute(0, 3, 1, 2)
        return y[:, :, :h, :w]


# ------------------------------------------------------------------ D1: PRIS enhancement
class Enhancer(nn.Module):
    """Small residual CNN: out = x + net(x). The last conv starts at zero -> identity at start.
    Used twice on the receiver side, as in PRIS:
      pre-enhance : on the received residual S_e (cover - received stego), before reveal
      post-enhance: on the revealed secret, after the inverse network
    """

    def __init__(self, c=None, width=None, depth=None):
        cfg = get_config().model.enhancer
        c = cfg.channels if c is None else c
        width = cfg.width if width is None else width
        depth = cfg.depth if depth is None else depth
        super().__init__()
        k = cfg.kernel_size
        slope = cfg.negative_slope
        layers = [nn.Conv2d(c, width, k, 1, 1), nn.LeakyReLU(slope, inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, k, 1, 1), nn.LeakyReLU(slope, inplace=True)]
        last = nn.Conv2d(width, c, k, 1, 1)
        if cfg.zero_init_last:
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*layers, last)

    def forward(self, x):
        return x + self.net(x)
