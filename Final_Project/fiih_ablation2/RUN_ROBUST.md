# FIIH configurable robust training and benchmark

This extension preserves `model.py` and the FIIH architecture. It adds differentiable image-channel attacks and YAML-driven training/evaluation.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-robust.txt
python test_fiih.py
```

Edit `config.yaml`: set `data.train_dir`, `data.val_dir`, `data.test_dir`, and output/checkpoint/benchmark paths.

## Train

```bash
python train_config.py --config config.yaml
```

Writes `training_log.csv`, `last.pt`, and `best.pt`.

## Evaluate

```bash
python evaluate_config.py --config config.yaml
# or
python evaluate_config.py --config config.yaml --checkpoint checkpoints/fiih_robust/best.pt
```

Writes `metrics.csv` and `summary.json` for clean, resize, Gaussian blur, crop, brightness, contrast, and saturation conditions.

## Precision modes

- `fp32`: full float32 (recommended baseline and safest).
- `fp16`: CUDA autocast + GradScaler.
- `bf16`: CUDA/CPU autocast where supported; no gradient scaler.
- `tf32`: float32 tensors with NVIDIA TF32 matmul/convolution acceleration.
- `bf32`: accepted alias for `tf32`; bfloat32 is not a standard floating-point format.

Start with fp32 and verify stability before switching to mixed precision. For CPU, fp16 is generally not recommended.

## Important implementation notes

- Batch size must be even: half the batch is cover images and half secret images, matching the existing repository's data pairing approach.
- Crop size must be divisible by 16. The existing FIIH wavelet/JPEG code assumes this.
- Validation and test pairing follow the original repository convention: the secret is the next image in the ordered folder, wrapping at the end. Use the same file ordering and datasets for comparisons.
- The training loop samples exactly one enabled attack per batch. Attack severity ramps linearly from the minimum toward the configured maximum over `attacks.warmup_epochs`.
- The crop parameter is retained image area. `0.70` means 70% of area retained, then resized back to original dimensions.
- This benchmark reports stego-vs-cover and recovered-secret-vs-secret PSNR/SSIM. No training or test run is performed automatically by packaging; run the commands on your machine with the actual datasets.
