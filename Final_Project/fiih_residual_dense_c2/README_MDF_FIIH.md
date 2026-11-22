# MDF-FIIH: MFI-Net-inspired multi-level dense FIIH

This repository extends the existing FIIH implementation. The original FIIH data protocol,
Haar DWT/IWT, affine coupling equations, cover-subtraction convention and receiver-side
field-pixel filling are retained. The optional `mfi_multilevel` feature mode replaces only
the `phi`, `rho`, and `theta` coupling subnetworks with a fusion of a five-layer residual
dense block (RDB) and a shape-preserving UCB-inspired branch.

## Install

```bash
python -m pip install -r requirements.txt
```

## Configure

Edit `config.yaml`:

- `model.feature_mode`: `mfi_multilevel` or `dense`
- `model.blocks`, `model.growth`, `model.clamp`
- `data.train`, `data.val`, `data.test`: independent cover/secret folders
- `training.device`: `auto`, `cpu`, or `cuda`
- `training.precision`: `float32`, `float16`, or `bfloat16`
- `training.patience`, `training.epochs`, optimizer settings
- `distortion`: attack activation probabilities and severity ranges

`data.crop_size` must be divisible by 16 because the differentiable JPEG simulation uses
8x8 DCT blocks and 4:2:0 chroma subsampling.

### Precision note

PyTorch does not define a `bfloat32` dtype. The supported choices are `float32`, `float16`,
and `bfloat16`. CPU `float16` training is rejected with a clear error; CPU `bfloat16` is
supported where the installed PyTorch CPU kernels support autocast. For CUDA, float16
uses GradScaler; bfloat16 does not require gradient scaling. Coupling arithmetic is kept
in float32 to protect inverse stability.

## Train and resume

```bash
python train_yaml.py --config config.yaml
```

Training automatically resumes from `results/checkpoints/last.pt` when
`training.auto_resume: true`. Checkpoints are loaded with `map_location` set to the
currently selected device, so a run can be resumed on CPU after CUDA training or vice
versa. The optimizer and scheduler state are restored too.

To start a fresh run, change `output_dir` or remove the old `results/checkpoints` folder.
To resume a particular checkpoint, set `training.resume_from`.

Outputs:

```text
results/
  checkpoints/  last.pt, best.pt, epoch_XXXX.pt
  metrics/      training.csv, latest_metrics.json, test_metrics.json
  plots/        training metric curves
  samples/      cover/secret/stego/recovered panels
```

## Attack sampling semantics

At each training batch, the parent `distortion.probability` controls whether an attack is
applied. If applied, one enabled child attack is sampled proportionally to its child
`probability`. Thus the supplied 0.30/0.40/0.30 values select Gaussian/JPEG/dropout,
respectively. `brightness_contrast.enabled: false` keeps that attack out of sampling.
Gaussian `std` is in normalized `[0,1]` image units; JPEG quality is sampled inclusively;
dropout fraction is sampled from zero to `max_fraction`. For dropout, the receiver uses
the known generated mask and the configured 4- or 9-field filling rule.

The training implementation uses differentiable JPEG simulation. The clean validation
and test metrics are measured without an attack; training metrics include the sampled
attack distribution.

## Tests

```bash
python test_hybrid.py
python test_fiih.py
```

`test_hybrid.py` checks the MDF-FIIH coupling inverse in float64, both field-filling
neighbourhood sizes, and YAML-driven attack dispatch.

## Architectural and protocol limitations

- FIIH's receiver requires the matching original cover image to recover the encoded
  residual. The implementation retains this requirement.
- The coupling core is mathematically invertible. The transmission channel is not:
  noise, quantisation, JPEG and dropout destroy information. Receiver-side field filling
  is an approximation for dropout, not an exact inverse.
- Cropping, resizing and geometric transformations are not in the supplied attack YAML.
  They require spatial registration and, for cropping, a redundancy/patch strategy.
  They are not silently enabled.
- The MFI-Net UCB is adapted to preserve the exact feature-map dimensions required by the
  coupling equations. GroupNorm is used rather than batch-statistic BatchNorm so the
  subnet is a deterministic function in both forward and inverse calls.
- `mfi_multilevel` checkpoints are not weight-compatible with the original `dense` subnet
  architecture. Use a separate output directory when switching feature modes.
