# DenseJIN (PyTorch)

PyTorch implementation inspired by:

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
`--no_distortion`). Corrected runs go to `results_reversible/` so they
start independently of the legacy checkpoints in `results/`. Re-running
the command resumes a compatible version-2 checkpoint in that directory.

### Robustness distortion pipeline (noise layer)

`distortions.py` (`DistortionPipeline`) implements a differentiable
noise layer — Gaussian noise, a mild blur blend, and a 10% resize — inserted **between the
embedding network's stego output and the extraction network's input**,
in training and inference:

```
cover, secret → DenseJIN embedding → stego image
                                         │
                                 normalized distortion pipeline
                                         │
                                 distorted stego image
                                         │
                                 DenseJIN extraction → recovered secret
```

All image tensors and channel outputs are clamped to `[0,1]`; the noise
standard deviation is expressed in that normalized range. The channel
settings are shared by training, validation, and inference. Use
`--no_distortion` during training or inference for a clean-channel run.

The transform itself is a series of affine-coupling blocks, so extraction
reverses the exact sequence used by embedding. Extraction uses a fixed zero
latent, and `L_latent` penalizes the embedding latent from drifting away
from zero. This makes the receiver's latent reproducible without sending
an extra image-sized tensor. The previous forward-only dense concatenation
and 1×1 channel squeeze were removed from the invertible path because the
channel squeeze discarded information that the reverse path could not
recover.

Outputs, written under `config.results_dir` (default
`./results_reversible`):

```
results_reversible/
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
python inference.py --checkpoint results_reversible/checkpoints/epoch_00099.pth \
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
| Reversible block sequence | `model/dim.py` | All configured affine-coupling blocks run in series and are inverted in reverse order. |
| Losses | `losses.py` | Cover, secret recovery, low-frequency, and zero-latent losses. |
| Metrics (Eq. 21-25) | `metrics.py` | PSNR, SSIM (11×11 Gaussian window), MAE, RMSE. |
| Algorithm 1 / 2 | `model/densejin.py` (`embed`, `extract`) | |
Legacy NIUM and CSM source files remain in the repository for reference;
the corrected model does not instantiate them. Existing checkpoints use
the old, non-reversible architecture and are rejected by the version-2
loader. Their files remain untouched in `results/`.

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
