"""CPU sanity tests. Run: python test_fiih.py (all test values come from config.yaml)."""
import torch
import torch.nn.functional as F

from config import get_config
from distortions import diff_jpeg, field_fill, infer_mask, random_dropout, real_jpeg, transmit
from metrics import fiih_loss, psnr, ssim
from model import FIIH
from wavelet import dwt, iwt

torch.manual_seed(get_config().tests.seed)


def smooth_images(b=None, size=None):
    cfg = get_config().tests.smooth_images
    b = cfg.batch if b is None else b
    size = cfg.size if size is None else size
    return F.interpolate(torch.rand(b, 3, cfg.low_res, cfg.low_res), size=size,
                         mode=cfg.mode, align_corners=cfg.align_corners)


def randomise(model, scale=None):
    """Un-zero the last convs so blocks are non-trivial (otherwise the net is the identity)."""
    scale = get_config().tests.randomise_scale if scale is None else scale
    last_name = f"c{get_config().model.dense.num_convs}"
    for blk in model.blocks:
        for dense in (blk.phi, blk.rho, blk.theta):
            last = getattr(dense, last_name)
            torch.nn.init.normal_(last.weight, std=scale)
            torch.nn.init.normal_(last.bias, std=scale)


def test_wavelet():
    cfg = get_config().tests.wavelet
    x = torch.rand(cfg.batch, cfg.channels, cfg.size, cfg.size)
    assert dwt(x).shape == (cfg.batch, cfg.channels * 4, cfg.size // 2, cfg.size // 2)
    assert (iwt(dwt(x)) - x).abs().max() < cfg.tolerance
    print("wavelet roundtrip OK")


def test_inn_exact_inverse():
    cfg = get_config().tests.inverse
    t = get_config().tests
    m = FIIH(n_blocks=cfg.blocks_double).double()
    randomise(m, t.randomise_scale)
    s = torch.rand(2, 3, cfg.size, cfg.size).double()
    s_e = m.hide(s)
    assert (s_e - s).abs().max() > cfg.nonzero_threshold, "network is still the identity"
    err = (m.reveal(s_e) - s).abs().max().item()
    print(f"INN hide->reveal max abs error (float64): {err:.2e}")
    assert err < cfg.tolerance_double
    # full pipeline, also in float32
    m32 = FIIH(n_blocks=cfg.blocks_float32)
    randomise(m32, t.randomise_scale_small)
    cover, secret = smooth_images(2, cfg.pipeline_size), smooth_images(2, cfg.pipeline_size)
    stego, rec = m32(cover, secret)
    err32 = (rec - secret).abs().max().item()
    print(f"{cfg.blocks_float32}-block float32 pipeline max abs error: {err32:.2e}")
    assert err32 < cfg.tolerance_float32
    mp = FIIH(n_blocks=cfg.blocks_plus, sign="plus")
    randomise(mp, t.randomise_scale_plus)
    _, rec = mp(cover, secret)
    assert (rec - secret).abs().max() < cfg.tolerance_plus
    print("'plus' (FIIH+) variant also inverts")


def test_field_fill():
    cfg = get_config().tests.field_fill
    k = get_config().model.fill.kernel_size
    resid = torch.ones(1, 3, cfg.size, cfg.size) * cfg.value
    mask = (torch.rand(1, 1, cfg.size, cfg.size) > cfg.value).float()
    out = field_fill(resid * mask, mask, k, 1)
    has_nb = F.max_pool2d(mask, k, 1, k // 2) > 0
    ok = torch.where(has_nb, out, torch.zeros_like(out))
    assert torch.allclose(ok[has_nb.expand_as(ok)], torch.full_like(ok[has_nb.expand_as(ok)], cfg.value),
                          atol=cfg.tolerance)
    # kept pixels are untouched
    assert torch.allclose(out * mask, resid * mask)
    dropped, m = random_dropout(torch.rand(2, 3, cfg.size, cfg.size) + cfg.noise, cfg.value)
    assert torch.equal(infer_mask(dropped), m)
    print("field fill + mask inference OK")


def test_jpeg_sim_vs_real():
    try:
        import torchvision  # noqa: F401
    except ImportError:
        print("torchvision missing -> skipped JPEG test")
        return
    cfg = get_config().tests.jpeg
    x = smooth_images(get_config().tests.smooth_images.batch, cfg.size)
    x = (x + cfg.noise * torch.randn_like(x)).clamp(0, 1)
    for q in get_config().attacks.jpeg.qualities:
        sim, real = diff_jpeg(x, q), real_jpeg(x, q)
        p_sim_real = psnr(sim, real).mean().item()
        p_sim_x, p_real_x = psnr(sim, x).mean().item(), psnr(real, x).mean().item()
        print(f"QF={q}: PSNR(sim,real)={p_sim_real:.1f} dB | sim-vs-orig {p_sim_x:.1f} | real-vs-orig {p_real_x:.1f}")
        assert p_sim_real > cfg.min_sim_real_psnr
    # gradients flow through both
    x.requires_grad_(True)
    diff_jpeg(x, cfg.gradient_quality).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    y = x.detach().clone().requires_grad_(True)
    real_jpeg(y, cfg.gradient_quality).sum().backward()
    assert torch.allclose(y.grad, torch.ones_like(y))
    print("JPEG sim close to libjpeg, gradients OK")


def test_ssim_psnr():
    cfg = get_config().tests.metrics
    x = smooth_images(2, cfg.size)
    assert abs(ssim(x, x).item() - 1) < cfg.max_ssim_error
    assert psnr(x, x).min() > cfg.min_perfect_psnr
    assert ssim(x, (x + cfg.noise * torch.randn_like(x)).clamp(0, 1)).item() < cfg.max_corrupted_ssim
    print("metrics OK")


def test_training_smoke():
    """Tiny model, tiny images: loss must go down and every attack path must backprop."""
    cfg = get_config().tests.smoke
    model = FIIH(n_blocks=cfg.blocks)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    cover, secret = smooth_images(cfg.batch, cfg.size), smooth_images(cfg.batch, cfg.size)
    first = last = None
    for step in range(cfg.steps):
        stego = model.make_stego(cover, model.hide(secret))
        att, mask = transmit(stego, "none")
        rec = model.reveal(model.receive_residual(cover, att, mask))
        loss, parts = fiih_loss(cover, stego, secret, rec)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
        opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
    print(f"smoke training: loss {first:.3f} -> {last:.3f}  (mse cover/stego {parts[0]:.2e})")
    assert last < cfg.loss_ratio * first
    for attack, strength in get_config().tests.variants.attacks:
        stego = model.make_stego(cover, model.hide(secret))
        att, mask = transmit(stego, attack, strength, get_config().attacks.jpeg.modes.simulated)
        rec = model.reveal(model.receive_residual(cover, att, mask))
        loss, _ = fiih_loss(cover, stego, secret, rec)
        loss.backward()
        assert torch.isfinite(loss)
    print("all attack paths backprop OK")


def randomise_all(model, scale=None):
    """Also open the gates of the add-on modules, so they really change the computation."""
    t = get_config().tests
    randomise(model, t.randomise_scale if scale is None else scale)
    for name, p in model.named_parameters():
        if name.endswith(".g"):
            torch.nn.init.constant_(p, t.gate_value)


def test_variants_invertible():
    """A1 (CBAM), A10 (Triplet), B1 (Swin) live inside the coupling subnets: FIIH must stay exactly
    invertible with them switched on and active."""
    cfg = get_config().tests.variants
    for kw in ({"attn": "cbam"}, {"attn": "triplet"}, {"swin": True}, {"attn": "cbam", "swin": True}):
        m = FIIH(n_blocks=cfg.blocks, **kw).double()
        randomise_all(m)
        s = torch.rand(2, 3, cfg.size, cfg.size).double()
        s_e = m.hide(s)
        err = (m.reveal(s_e) - s).abs().max().item()
        print(f"{kw}: hide->reveal max abs error (float64) {err:.2e}")
        assert err < cfg.tolerance
    # Swin pads when the subband is not a multiple of the window (48x48 image -> 24x24 subband)
    m = FIIH(n_blocks=cfg.blocks_padding, swin=True).double()
    randomise_all(m)
    s = torch.rand(1, 3, cfg.padding_size, cfg.padding_size).double()
    assert (m.reveal(m.hide(s)) - s).abs().max() < cfg.tolerance
    print("Swin with padding also inverts")


def test_variants_start_as_baseline():
    """Gated / zero-initialised add-ons: a variant loaded from a baseline checkpoint (strict=False)
    must compute exactly what the baseline computes."""
    cfg = get_config().tests.variants
    base = FIIH(n_blocks=cfg.blocks)
    randomise(base)
    cover, secret = smooth_images(2, get_config().tests.smoke.size), smooth_images(2, get_config().tests.smoke.size)
    stego0, rec0 = base(cover, secret)
    for kw in ({"attn": "cbam"}, {"attn": "triplet"}, {"swin": True}, {"enhance": True},
               {"attn": "cbam", "swin": True, "enhance": True}):
        v = FIIH(n_blocks=cfg.blocks, **kw)
        missing, unexpected = v.load_state_dict(base.state_dict(), strict=False)
        assert not unexpected and missing
        stego, rec = v(cover, secret)
        assert torch.allclose(stego, stego0, atol=cfg.baseline_tolerance) and \
               torch.allclose(rec, rec0, atol=cfg.baseline_tolerance), kw
    print("every variant starts identical to the baseline it was loaded from")


def test_variants_train():
    cfg = get_config().tests.variants
    smoke = get_config().tests.smoke
    for kw in ({"attn": "cbam"}, {"attn": "triplet"}, {"swin": True}, {"enhance": True}):
        model = FIIH(n_blocks=cfg.train_blocks, **kw)
        opt = torch.optim.Adam(model.parameters(), lr=smoke.learning_rate)
        cover, secret = smooth_images(smoke.batch, smoke.size), smooth_images(smoke.batch, smoke.size)
        first = None
        for _ in range(cfg.train_steps):
            stego = model.make_stego(cover, model.hide(secret))
            att, mask = transmit(stego, "jpeg", get_config().attacks.jpeg.qualities[1],
                                 get_config().attacks.jpeg.modes.simulated)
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
