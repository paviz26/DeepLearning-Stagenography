"""CPU sanity tests. Run: python test_fiih.py"""
import torch
import torch.nn.functional as F

from distortions import diff_jpeg, field_fill, infer_mask, random_dropout, real_jpeg, transmit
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
    err = (m.reveal(s_e) - s).abs().max().item()
    print(f"INN hide->reveal max abs error (float64): {err:.2e}")
    assert err < 1e-8
    # full pipeline, also in float32
    m32 = FIIH(n_blocks=16)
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


def randomise_all(model, scale=0.05):
    """Also open the gates of the add-on modules, so they really change the computation."""
    randomise(model, scale)
    for name, p in model.named_parameters():
        if name.endswith(".g"):
            torch.nn.init.constant_(p, 0.5)


def test_variants_invertible():
    """A1 (CBAM), A10 (Triplet), B1 (Swin) live inside the coupling subnets: FIIH must stay exactly
    invertible with them switched on and active."""
    for kw in ({"attn": "cbam"}, {"attn": "triplet"}, {"swin": True}, {"attn": "cbam", "swin": True}):
        m = FIIH(n_blocks=3, **kw).double()
        randomise_all(m)
        s = torch.rand(2, 3, 32, 32).double()
        s_e = m.hide(s)
        err = (m.reveal(s_e) - s).abs().max().item()
        print(f"{kw}: hide->reveal max abs error (float64) {err:.2e}")
        assert err < 1e-8
    # Swin pads when the subband is not a multiple of the window (48x48 image -> 24x24 subband)
    m = FIIH(n_blocks=2, swin=True).double()
    randomise_all(m)
    s = torch.rand(1, 3, 48, 48).double()
    assert (m.reveal(m.hide(s)) - s).abs().max() < 1e-8
    print("Swin with padding also inverts")


def test_variants_start_as_baseline():
    """Gated / zero-initialised add-ons: a variant loaded from a baseline checkpoint (strict=False)
    must compute exactly what the baseline computes."""
    base = FIIH(n_blocks=3)
    randomise(base)
    cover, secret = smooth_images(2, 64), smooth_images(2, 64)
    stego0, rec0 = base(cover, secret)
    for kw in ({"attn": "cbam"}, {"attn": "triplet"}, {"swin": True}, {"enhance": True},
               {"attn": "cbam", "swin": True, "enhance": True}):
        v = FIIH(n_blocks=3, **kw)
        missing, unexpected = v.load_state_dict(base.state_dict(), strict=False)
        assert not unexpected and missing
        stego, rec = v(cover, secret)
        assert torch.allclose(stego, stego0, atol=1e-6) and torch.allclose(rec, rec0, atol=1e-6), kw
    print("every variant starts identical to the baseline it was loaded from")


def test_variants_train():
    for kw in ({"attn": "cbam"}, {"attn": "triplet"}, {"swin": True}, {"enhance": True}):
        model = FIIH(n_blocks=2, **kw)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        cover, secret = smooth_images(4, 64), smooth_images(4, 64)
        first = None
        for _ in range(25):
            stego = model.make_stego(cover, model.hide(secret))
            att, mask = transmit(stego, "jpeg", 40, "sim")
            rec = model.reveal(model.receive_residual(cover, att, mask))
            loss, _ = fiih_loss(cover, stego, secret, rec)
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = loss.item() if first is None else first
        gates = [p.item() for n, p in model.named_parameters() if n.endswith(".g")]
        moved = any(abs(g) > 0 for g in gates) if gates else True
        print(f"{kw}: loss {first:.2f} -> {loss.item():.2f}" + (f", gates moved off 0: {moved}" if gates else ""))
        assert loss.item() < first and moved


if __name__ == "__main__":
    test_variants_invertible()
    test_variants_start_as_baseline()
    test_variants_train()
    test_wavelet()
    test_inn_exact_inverse()
    test_field_fill()
    test_ssim_psnr()
    test_jpeg_sim_vs_real()
    test_training_smoke()
    print("ALL OK")
