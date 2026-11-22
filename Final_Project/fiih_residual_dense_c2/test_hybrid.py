"""Focused tests for MDF-FIIH and configurable attacks. Run: python test_hybrid.py"""
import torch
from model import FIIH
from distortions import field_fill
from train_yaml import apply_configured_distortion
from wavelet import dwt, iwt


def test_invertibility():
    torch.manual_seed(7)
    model=FIIH(n_blocks=3,feature_mode="mfi_multilevel",growth=8).double()
    # Activate the final projections so the test is not merely identity-at-init.
    for p in model.parameters():
        if p.ndim>=2 and torch.count_nonzero(p)==0:
            torch.nn.init.normal_(p,std=0.01)
    x=torch.rand(2,3,32,32,dtype=torch.float64)
    z=model.hide(x); rec=model.reveal_core(z)
    err=(rec-x).abs().max().item()
    print("MDF-FIIH inverse max error:",err)
    assert err<1e-8
    assert dwt(iwt(dwt(x))).shape==dwt(x).shape


def test_field_fill_shapes():
    x=torch.rand(2,3,32,32); mask=(torch.rand(2,1,32,32)>0.2).float()
    for k in (2,3):
        y=field_fill(x*mask,mask,k=k,iters=2)
        assert y.shape==x.shape and torch.isfinite(y).all()


def test_attacks():
    x=torch.rand(2,3,32,32)
    cfg={"distortion":{"enabled":True,"probability":1,
      "gaussian":{"enabled":True,"probability":1,"std_min":0.001,"std_max":0.01},
      "jpeg":{"enabled":False,"probability":0},"dropout":{"enabled":False,"probability":0},
      "brightness_contrast":{"enabled":False,"probability":0}}}
    y,mask,name=apply_configured_distortion(x,cfg)
    assert y.shape==x.shape and mask is None and name.startswith("gaussian")

if __name__=="__main__":
    test_invertibility(); test_field_fill_shapes(); test_attacks(); print("All MDF-FIIH tests passed")
