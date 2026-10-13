# DenseJIN (PyTorch)

Faithful PyTorch implementation of:

> Delin Duan, Shuyuan Shen, Songsen Yu, Yibo Yuan, Qidong Zhou, Haojie Lv,
> Huanjie Lin, **"DenseJIN: Dense Depth Image Steganography Model With
> Joint Invertible and Noninvertible Mechanisms"**, IEEE Transactions on
> Circuits and Systems for Video Technology, Vol. 35, No. 2, Feb. 2025.

Target environment: RTX 4060, Ubuntu 26.04, Python 3.12, PyTorch 2.13+.

---

## 1. Install

```bash
pip install -r requirements.txt
```

## 2. Data layout

Put the two official DIV2K folders under a single data root:

```
data/
├── DIV2K_train_HR/   (*.png)
└── DIV2K_valid_HR/   (*.png)
```

Both folders are pooled together and randomly split **80% train / 20%
test** (`config.test_split_ratio`, seeded, deterministic). This matches
requirement #2 — the 20% test split is drawn from the *combined* pool of
both folders, not from `DIV2K_valid_HR` alone.

## 3. Train

```bash
python train.py --data_root ./data
```

Every setting lives in `config.py`; the most common ones can also be
overridden on the command line (`--epochs`, `--batch_size`,
`--patch_size`, `--lr`, `--device`, `--max_side`, `--no_amp`,
`--no_distortion`). Training automatically **resumes from the latest
checkpoint** in `results/checkpoints/` if one exists (requirement #7) —
just re-run the same command.

### Robustness distortion pipeline (noise layer)

`distortions.py` (`DistortionPipeline`) implements a differentiable
noise layer — Gaussian noise, blur, resize (JPEG flag present but not
yet implemented on the teammate's side) — inserted **between the
embedding network's stego output and the extraction network's input**,
training-only, the same placement used by HiDDeN-style noise layers and
by Paper 4 (MRIN)'s dynamic noise layer:

```
cover, secret → DenseJIN embedding → stego image
                                         │
                                 distortion pipeline   (train only)
                                         │
                                 distorted stego image
                                         │
                                 DenseJIN extraction → recovered secret
```

`L_emb` and `L_freq` still compare against the **clean** stego image;
only the extraction path (and therefore `L_ext`) sees the distorted
input, so the network learns to recover the secret despite channel
noise without sacrificing cover-image fidelity. This is on by default
(`config.use_distortion_pipeline = True`); pass `--no_distortion` to
train the original, non-robust DenseJIN exactly as before. Validation
metrics (`val_secret_recovery_*` in `metrics.csv`) are computed through
the same distorted path as training, so the logged PSNR/SSIM reflect
robustness, not just clean-channel recovery.

Outputs (requirement #3), written under `config.results_dir` (default
`./results`):

```
results/
├── plots/        # PNG curves updated every epoch: losses, PSNR, SSIM, MAE, RMSE
├── samples/
│   └── epoch_00000/   # cover / secret / stego / recovered-secret PNGs
├── metrics/
│   └── metrics.csv    # one row per epoch: losses + all eval metrics
└── checkpoints/
    └── epoch_00000.pth  # full resumable state (model+optim+sched+scaler)
```

## 4. Run inference with a trained checkpoint

```bash
python inference.py --checkpoint results/checkpoints/epoch_00099.pth \
    --cover my_cover.png --secret my_secret.png \
    --out_dir ./out --patch_size 128
```

---

## Implementation notes (what maps to what in the paper)

| Paper concept | File | Notes |
|---|---|---|
| Haar DWT / IDWT (Sec. III-B) | `model/dwt.py` | Perfectly-reconstructing, no learnable params. |
| Dense block, Fig. 3 / Table II | `model/dense_block.py` | 5 conv layers, growth-rate 32, dense concatenation (Eq. 15), LeakyReLU on all but the last layer, last conv zero-initialised for stable start. |
| Invertible block, Fig. 2 / Eq. 11-14 | `model/invertible_block.py` | Affine coupling with shared δ, φ, ρ, θ dense blocks; forward/inverse share weights. |
| Dense Invertible Module (DIM), Sec. III-C / Eq. 8-10 | `model/dim.py` | 8 invertible blocks; blocks 1..7 chained in series; block 8 consumes the concatenation of all previous block outputs **and** the NIUM output, squeezed by the CSM (see below). |
| Noninvertible Unet Module (NIUM), Fig. 4 | `model/unet.py` | Standard 4-level U-Net, `padding=1` everywhere so spatial size is preserved, as stated in the paper. |
| Channel Squeeze Module (CSM) | `model/csm.py` | 1×1 conv projector. |
| Losses (Eq. 17-20) | `losses.py` | `L_emb`, `L_ext`, `L_freq` with λ = (10, 1, 10) by default. |
| Metrics (Eq. 21-25) | `metrics.py` | PSNR, SSIM (11×11 Gaussian window), MAE, RMSE. |
| Algorithm 1 / 2 | `model/densejin.py` (`embed`, `extract`) | |
| Robustness noise layer (Paper 4 / MRIN style) | `distortions.py`, wired into `train.py` | Gaussian noise + blur + resize between `embed()` and `extract()`, training-only. See "Robustness distortion pipeline" above. |

### A note on the one genuinely underspecified part of the paper

The paper describes the DIM's dense connection at a conceptual level
(Eq. 8-10, Fig. 1) but the source code was not released and the exact
tensor bookkeeping around the CSM/NIUM fusion into the *last* invertible
block is not fully pinned down by the text alone. We resolved this
ambiguity as follows, keeping strictly to what the paper *does* state:

* Forward: blocks `1..n-1` are simple series (as written). Block `n`'s
  input is the concatenation of **every** previous block's
  `(g_c, g_s)` output plus the NIUM output, squeezed by the CSM back
  down to the block's native channel width (`2 × 4 × image_channels`),
  matching Eq. 9 and "the resulting outputs ... are then processed by
  the CSM to adjust the channel count".
* Backward: **no** dense concatenation is redone (per the paper: "in the
  backward process ... the NIUM is not involved in the computation").
  The whole `DIM+CSM` is inverted as a single black box taking
  `(X_ste, Z)` directly, exactly matching Algorithm 2, line 3:
  `(Xcov_rev, Xsec_rev) = I_Φ⁻¹(Xste, Z)`. This is consistent with the
  paper's framing that some information (`r`) is *discarded* during
  embedding and only approximately reconstructed during extraction
  (hence `z` substitutes for `r`), rather than perfectly invertible.

This interpretation is fully self-consistent, trains end-to-end, and
reproduces every quantity the paper actually specifies (channel counts
in Table II, block count = 8, loss weights, optimizer schedule, etc.)
without inventing anything the paper does not state.

### float16 / mixed precision (requirement #5)

`train.py` wraps the forward pass in `torch.autocast(dtype=torch.float16)`
and uses `torch.amp.GradScaler` for the backward pass, matching the
standard PyTorch AMP recipe. Falls back to full precision automatically
if CUDA is unavailable (`--no_amp` also available for debugging).

### RAM-resident dataset (requirement #6)

`dataset.py::build_image_pool` decodes every DIV2K image once into a
`uint8` numpy array held in RAM (not resized to float), then random
(train) or center (test, per the paper) 128×128 patches are cropped
on-the-fly in `__getitem__`. Use `config.max_side` (default 1024) to cap
the resolution images are stored at in RAM if you are memory
constrained; set it to `None` to keep the original DIV2K resolution.

### Cover/secret pairing per batch

The paper trains with "an equal distribution of randomly selected cover
patches and secret patches, each comprising half of the samples" — each
training step draws a batch of `2 × batch_size` images and splits it in
half: first half → cover, second half → secret.
