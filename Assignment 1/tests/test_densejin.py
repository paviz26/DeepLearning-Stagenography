import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "Ankur"))
from DenseJIN.model import HaarDWT, HaarIDWT, DenseJIN
from DenseJIN.model.invertible_block import AffineCouplingBlock
from DenseJIN.model.nium import NIUM


def test_haar_round_trip():
    x=torch.randn(2,3,64,64); y=HaarIDWT()(HaarDWT()(x))
    assert torch.max((x-y).abs()) < 1e-6

def test_affine_block_round_trip():
    block=AffineCouplingBlock(12,growth=4,layers=1).eval(); c,s=torch.randn(1,12,8,8),torch.randn(1,12,8,8)
    with torch.no_grad(): rc,rs=block.inverse(*block(c,s))
    assert torch.max((c-rc).abs()) < 1e-5 and torch.max((s-rs).abs()) < 1e-5

def test_nium_shape():
    assert NIUM(24,12,4)(torch.randn(1,24,32,32)).shape == (1,12,32,32)

def test_densejin_shapes():
    model=DenseJIN(num_blocks=2,dense_growth=4,dense_layers=1,nium_base=4).eval(); c,s=torch.rand(1,3,64,64),torch.rand(1,3,64,64)
    with torch.no_grad(): out=model(c,s)
    assert out["stego"].shape == c.shape and out["recovered_secret"].shape == s.shape
