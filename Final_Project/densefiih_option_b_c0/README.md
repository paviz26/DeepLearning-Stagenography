# DenseFIIH Option-B

A configurable PyTorch baseline combining DenseJIN-inspired dense feature processing
with FIIH-inspired affine coupling blocks. The receiver decodes from the stego image
alone; it does not require the original cover image.

## Important limitation

Option B cannot preserve the strict mathematical bijectivity of original FIIH:
two full-resolution images (cover and secret) are compressed into one transmitted
full-resolution image. The coupling stack is invertible internally, but the full
sender-to-receiver mapping includes learned projections and is therefore approximate.
Recovery quality, payload capacity and imperceptibility must be measured empirically.

The JPEG layer in this baseline is a differentiable quantisation approximation, not
a bit-exact JPEG codec. Crop and resize augmentation restore the tensor to its original
shape after simulating the edit. Robust recovery from information removed by cropping
cannot be guaranteed.

## Dataset layout

There is a **single image folder per split** (no separate cover/secret
folders). Each batch drawn from a folder is split into two equal halves: the
first half is used as cover and the second half as secret, as in the PRIS
loader.

```text
data/
  train/ 000001.png ...
  val/   ...
  test/  ...
```

`data.data_root` is the base directory; the `folder` entries may be absolute
or relative to it. Images are loaded once into RAM as `uint8` arrays (use
`data.max_side` to downscale very large images, or `null` to keep them at full
resolution). Training samples random `data.patch_size` patches; validation and
evaluation use deterministic center crops. Note that the loader batch size is
twice the model batch size because each batch is split in half. Set all paths
and image/model/training parameters in `config.yaml`.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py --config config.yaml
```

Training resumes automatically from `results/checkpoints/latest.pt` when
`training.resume: true`. Set `training.force_fresh: true` to ignore an existing
checkpoint and start over. Checkpoints include model, optimizer, scheduler, scaler,
epoch, best metric and config.

## Evaluation

```bash
python evaluate.py --config config.yaml --split test
```

## Receiver inference (stego image only)

```bash
python infer.py --config config.yaml \
  --checkpoint results/checkpoints/best.pt \
  --stego path/to/stego.png \
  --output recovered_secret.png
```

## Precision

Supported config values:

- `float32`
- `float16`
- `bfloat16`
- `bfloat32` (accepted as an alias for float32 because PyTorch does not define a bfloat32 dtype)

AMP is enabled only on CUDA for float16/bfloat16. CPU training runs in float32.

## Results

The following folders are created and populated:

- `results/checkpoints`: latest, best and periodic checkpoints
- `results/metrics`: CSV training and evaluation metrics
- `results/plots`: metric curves
- `results/samples`: periodic stego/reconstruction samples and evaluation outputs
