# DenseFIIH Option A

This project implements an FIIH-style cover-dependent hiding/revealing pipeline
with DenseJIN-inspired dense subnetworks inside the affine coupling functions.

## Architecture and source fidelity

The FIIH paper's method is implemented as:
1. Haar DWT of the secret image (RGB -> 12 wavelet channels).
2. Split the 12 channels into two six-channel halves.
3. Apply the shared FIIH affine coupling stack:
   u1' = u1 + phi(u2)
   u2' = u2 * exp(sigma(rho(u1'))) + theta(u1')
4. Haar IWT to obtain the encoded secret residual.
5. Generate stego image as cover - encoded residual.
6. At the receiver, retrieve the matching original cover, compute cover - stego,
   DWT the residual and run the exact inverse coupling stack.

DenseJIN-inspired DenseBlocks are used inside phi/rho/theta. DenseJIN's NIUM
(modified U-Net) is not inserted into the invertible secret transform: it is a
forward-only noninvertible branch, and cannot be recomputed at the receiver from
the cover alone. Inserting it directly would invalidate FIIH's shared inverse.
This implementation therefore keeps the reversible data path exact and adopts
the dense coupling-function design. This is a deliberate hybrid design choice.

## DIV2K dataset

Expected flat folder layout:

```text
DIV2K/
  train/    # training HR images
  val/      # validation HR images
  test/     # held-out test images
```

The loader recursively finds image files. It independently pairs two different
images from the same split as cover and secret. This matches the paper's
random cover/secret pairing approach. Training uses random crops; validation
and testing use center crops by default.

Set the three split paths in `config.yaml`. If your validation folder is named
`valid`, change `data.val_dir` accordingly. If DIV2K test images are not locally
available, supply a held-out test directory; do not point test to train.

## Important note on DIV2K official splits

The commonly distributed DIV2K training set has 800 HR images and validation
has 100 HR images. Some mirrors do not provide a public test HR directory.
The code does not download data or infer missing splits; configure paths to
the actual directories you have.

## Install and train

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py --config config.yaml
```

Training resumes by default from `results/checkpoints/latest.pt`, including
model, optimizer, scheduler, AMP scaler, patience counter, best metric and RNG
states. Set `training.force_fresh: true` to deliberately start from scratch.
The `epochs` value is the total target epoch, not additional epochs.

## Early stopping

Configure `patience.enabled`, `patience.monitor`, `patience.mode`,
`patience.epochs`, and `patience.min_delta`. Default monitor is validation
secret PSNR. `best.pt` stores the best model. `latest.pt` preserves the
interrupted training state.

## Precision

Accepted values:
- `float32`
- `float16`
- `bfloat16`
- `bfloat32` (PyTorch does not expose a bfloat32 dtype; accepted as float32)

CUDA AMP is enabled only for float16/bfloat16. On CPU the model runs in FP32.

## Receiver inference

Option A requires the original cover image at the receiver:

```bash
python infer.py --config config.yaml \
  --checkpoint results/checkpoints/best.pt \
  --cover original_cover.png \
  --stego received_stego.png \
  --output recovered_secret.png
```

For a stego image that has undergone zero-valued pixel dropout, enable the
paper-inspired field-pixel filling stage:

```bash
python infer.py --config config.yaml \
  --checkpoint results/checkpoints/best.pt \
  --cover original_cover.png \
  --stego dropout_received.png \
  --dropout \
  --output recovered_secret.png
```

## Results

- `results/checkpoints`: latest, best, periodic and early-stopped checkpoints
- `results/metrics`: CSV training/evaluation metrics
- `results/plots`: training/validation curves
- `results/samples`: one labeled four-panel comparison image per epoch, plus
  individual cover, secret, stego and recovered samples at each `sample_every`
  interval

## Distortion notes

The training channel includes Gaussian noise, JPEG-like differentiable
quantisation, and pixel dropout. JPEG training is an approximation; evaluation
uses real JPEG round-tripping. For dropout, the receiver applies the FIIH-style
field-pixel filling procedure to the extracted residual before the inverse INN.

The bounded-tanh residual parameterisation is an engineering addition to keep
the stego image in the valid [0,1] range. It is inverted with atanh at the
receiver. Its symmetric margin is small at cover pixels close to 0 or 1, so
those pixels carry less residual capacity. Set `embedding.range_mode: direct`
to disable it, but direct mode may produce out-of-range stego pixels and
clipping will destroy exact recovery.
