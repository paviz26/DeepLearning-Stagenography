"""CPU sanity tests. Run: python test_fiih.py"""
import torch
import torch.nn.functional as F

from distortions import (
    apply_channel_attack, apply_extended_attack, diff_jpeg, field_fill, field_pixel_fill,
    infer_mask, random_dropout, real_jpeg, transmit,
)
from metrics import fiih_loss, psnr, ssim
from model import FIIH
from wavelet import dwt, iwt

torch.manual_seed(0)


def smooth_images(b=4, size=64):
    return F.interpolate(torch.rand(b, 3, 8, 8), size=size, mode="bilinear", align_corners=False)


def randomise(model, scale=0.05):
    """Un-zero the last convs so blocks are non-trivial (otherwise the net is the identity)."""
    for blk in model.blocks:
        for dense in (blk.phi, blk.rho, blk.theta):
            torch.nn.init.normal_(dense.c5.weight, std=scale)
            torch.nn.init.normal_(dense.c5.bias, std=scale)


def test_wavelet():
    x = torch.rand(2, 3, 32, 32)
    assert dwt(x).shape == (2, 12, 16, 16)
    assert (iwt(dwt(x)) - x).abs().max() < 1e-6
    print("wavelet roundtrip OK")


def test_inn_exact_inverse():
    m = FIIH(n_blocks=6).double()
    randomise(m)
    s = torch.rand(2, 3, 32, 32).double()
    s_e = m.hide(s)
    assert (s_e - s).abs().max() > 1e-3, "network is still the identity"
    err = (m.reveal_core(s_e) - s).abs().max().item()
    print(f"INN hide->reveal max abs error (float64): {err:.2e}")
    assert err < 1e-8
    # full pipeline, also in float32
    m32 = FIIH(n_blocks=16, msma=False, receiver_enhancement=False)
    randomise(m32, 0.02)
    cover, secret = smooth_images(2, 64), smooth_images(2, 64)
    stego, rec = m32(cover, secret)
    err32 = (rec - secret).abs().max().item()
    print(f"16-block float32 pipeline max abs error: {err32:.2e}")
    assert err32 < 1e-3
    mp = FIIH(n_blocks=4, sign="plus")
    randomise(mp, 0.02)
    _, rec = mp(cover, secret)
    assert (rec - secret).abs().max() < 1e-4
    print("'plus' (FIIH+) variant also inverts")


def test_field_fill():
    resid = torch.ones(1, 3, 16, 16) * 0.5
    mask = (torch.rand(1, 1, 16, 16) > 0.5).float()
    out = field_fill(resid * mask, mask, 3, 1)
    has_nb = F.max_pool2d(mask, 3, 1, 1) > 0
    ok = torch.where(has_nb, out, torch.zeros_like(out))
    assert torch.allclose(ok[has_nb.expand_as(ok)], torch.full_like(ok[has_nb.expand_as(ok)], 0.5), atol=1e-6)
    # kept pixels are untouched
    assert torch.allclose(out * mask, resid * mask)
    dropped, m = random_dropout(torch.rand(2, 3, 16, 16) + 0.1, 0.5)
    assert torch.equal(infer_mask(dropped), m)
    print("field fill + mask inference OK")


def test_configured_channel_attacks():
    x = smooth_images(2, 64)
    cfg = {
        "enabled": True,
        "probability": 1.0,
        "gaussian": {"enabled": True, "probability": 1.0, "std_min": 0.0, "std_max": 0.0},
        "jpeg": {"enabled": True, "probability": 1.0, "quality_min": 90, "quality_max": 90},
        "dropout": {"enabled": True, "probability": 1.0, "max_fraction": 0.1},
        "brightness_contrast": {"enabled": False},
    }
    received, mask = apply_channel_attack(x, cfg)
    assert received.shape == x.shape and torch.isfinite(received).all()
    assert mask.shape == (x.size(0), 1, x.size(2), x.size(3))
    assert torch.equal(received * (1 - mask), torch.zeros_like(received))

    residual = torch.full((1, 3, 5, 5), 0.5)
    mask = torch.ones(1, 1, 5, 5)
    mask[:, :, 2, 2] = 0
    for field_size in (4, 9):
        filled = field_pixel_fill(residual * mask, mask, field_size)
        assert torch.allclose(filled, residual)
    print("config-driven channel attacks and 4/9-field filling OK")


def test_jpeg_sim_vs_real():
    try:
        import torchvision  # noqa: F401
    except ImportError:
        print("torchvision missing -> skipped JPEG test")
        return
    x = smooth_images(4, 64)
    x = (x + 0.03 * torch.randn_like(x)).clamp(0, 1)
    for q in (20, 40, 80):
        sim, real = diff_jpeg(x, q), real_jpeg(x, q)
        p_sim_real = psnr(sim, real).mean().item()
        p_sim_x, p_real_x = psnr(sim, x).mean().item(), psnr(real, x).mean().item()
        print(f"QF={q}: PSNR(sim,real)={p_sim_real:.1f} dB | sim-vs-orig {p_sim_x:.1f} | real-vs-orig {p_real_x:.1f}")
        assert p_sim_real > 28
    # gradients flow through both
    x.requires_grad_(True)
    diff_jpeg(x, 40).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    y = x.detach().clone().requires_grad_(True)
    real_jpeg(y, 40).sum().backward()
    assert torch.allclose(y.grad, torch.ones_like(y))
    print("JPEG sim close to libjpeg, gradients OK")



def test_option2_attacks():
    x = smooth_images(2, 64)
    for attack, strength in (("resize", 0.8), ("crop", 0.8), ("blur", 1.0),
                             ("brightness", 0.1), ("contrast", 1.1), ("saturation", 1.1)):
        y, mask = apply_extended_attack(x, attack, strength)
        assert y.shape == x.shape and torch.isfinite(y).all()
        if attack == "crop":
            assert mask is not None and mask.shape == (x.size(0), 1, x.size(2), x.size(3))
        else:
            assert mask is None
    print("Option-2 geometric/photometric attacks preserve aligned tensor shapes")


def test_ssim_psnr():
    x = smooth_images(2, 64)
    assert abs(ssim(x, x).item() - 1) < 1e-5
    assert psnr(x, x).min() > 90
    assert ssim(x, (x + 0.2 * torch.randn_like(x)).clamp(0, 1)).item() < 0.9
    print("metrics OK")


def test_training_smoke():
    """Tiny model, tiny images: loss must go down and every attack path must backprop."""
    model = FIIH(n_blocks=4)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    cover, secret = smooth_images(4, 64), smooth_images(4, 64)
    first = last = None
    for step in range(60):
        stego = model.make_stego(cover, model.hide(secret))
        att, mask = transmit(stego, "none")
        rec = model.reveal(model.receive_residual(cover, att, mask))
        loss, parts = fiih_loss(cover, stego, secret, rec)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
    print(f"smoke training: loss {first:.3f} -> {last:.3f}  (mse cover/stego {parts[0]:.2e})")
    assert last < 0.8 * first
    for attack, strength in (("gaussian", 20), ("dropout", 0.5), ("jpeg", 40)):
        stego = model.make_stego(cover, model.hide(secret))
        att, mask = transmit(stego, attack, strength, "sim")
        rec = model.reveal(model.receive_residual(cover, att, mask))
        loss, _ = fiih_loss(cover, stego, secret, rec)
        loss.backward()
        assert torch.isfinite(loss)
    print("all attack paths backprop OK")


if __name__ == "__main__":
    test_wavelet()
    test_inn_exact_inverse()
    test_field_fill()
    test_configured_channel_attacks()
    test_option2_attacks()
    test_ssim_psnr()
    test_jpeg_sim_vs_real()
    test_training_smoke()
    print("ALL OK")
