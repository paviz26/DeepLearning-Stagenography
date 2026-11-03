"""
losses.py
==========
Loss functions of Section III-E.

    L_emb  (Eq. 17): ||x_cov - x_ste||        cover vs stego
    L_ext  (Eq. 18): ||x_sec - x_sec_rec||    secret vs recovered secret
    L_freq (Eq. 19): ||H(x_cov)_LL - H(x_ste)_LL||   low-freq wavelet loss
    L_total(Eq. 20): lambda_emb*L_emb + lambda_ext*L_ext + lambda_freq*L_freq
"""

import torch
import torch.nn as nn

from model.dwt import HaarDWT, get_LL


def _norm(norm_type: str):
    if norm_type == "l1":
        return nn.L1Loss()
    elif norm_type == "l2":
        return nn.MSELoss()
    raise ValueError(f"norm_type must be 'l1' or 'l2', got {norm_type}")


class DenseJINLoss(nn.Module):
    def __init__(self, lambda_emb: float = 10.0, lambda_ext: float = 1.0,
                 lambda_freq: float = 10.0, norm_type: str = "l2"):
        super().__init__()
        self.lambda_emb = lambda_emb
        self.lambda_ext = lambda_ext
        self.lambda_freq = lambda_freq

        self.emb_norm = _norm(norm_type)
        self.ext_norm = _norm(norm_type)
        self.freq_norm = _norm(norm_type)

        self.dwt = HaarDWT()

    def forward(self, x_cov, x_ste, x_sec, x_sec_rec):
        l_emb = self.emb_norm(x_ste, x_cov)
        l_ext = self.ext_norm(x_sec_rec, x_sec)

        cov_ll = get_LL(self.dwt(x_cov))
        ste_ll = get_LL(self.dwt(x_ste))
        l_freq = self.freq_norm(ste_ll, cov_ll)

        total = (self.lambda_emb * l_emb +
                 self.lambda_ext * l_ext +
                 self.lambda_freq * l_freq)

        return total, {
            "loss_total": total.item(),
            "loss_emb": l_emb.item(),
            "loss_ext": l_ext.item(),
            "loss_freq": l_freq.item(),
        }
