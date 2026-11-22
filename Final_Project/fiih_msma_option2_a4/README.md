# FIIH-MSMA: Robust Option-2 Implementation

This project extends the supplied FIIH reference implementation with **Multi-Scale Median Attention (MSMA)** and a configurable receiver-side robustness pipeline.

## Architecture

1. Secret image -> Haar DWT -> split into two six-channel tensors.
2. A sequence of affine invertible coupling blocks. Each `phi`, `rho`, and `theta` dense subnet now contains MSMA after dense feature concatenation and before the output projection.
3. Haar IWT produces the hiding residual. Stego generation retains the reference sign convention (`cover - residual` by default).
4. Transmission channel simulates Gaussian noise, pixel dropout, JPEG, resize, crop/zoom, blur, brightness, contrast, and saturation.
5. Receiver computes the residual using the corresponding cover, applies dropout field filling when a mask is available, applies optional pre-enhancement, then runs the exact inverse coupling core and optional post-enhancement.

**Invertibility boundary:** MSMA is deterministic and shape-preserving, so it can be used inside the coupling subnetworks without changing the affine-coupling inverse equations. `FIIH.reveal_core()` is the exact inverse of `hide()`. Receiver-side pre/post enhancement is outside that exact inverse and the complete enhanced `reveal()` path is not claimed to be mathematically exact.

**Cover requirement:** as in the reference FIIH protocol, the receiver needs the matching original cover image to recover the residual.

## Configuration

All experiment settings are in `config.yaml`:

- dataset paths (`data.train_dir`, `data.val_dir`, `data.test_dir`); each may be a folder, a single image, or a `.txt` manifest containing image paths
- image crop size, crops per image, workers
- number of invertible blocks, clamp, MSMA reduction/shuffle/kernel settings
- receiver enhancement width/depth
- epochs, batch size, optimizer, learning rate, scheduler, gradient clipping
- precision, attack list/strength ranges, JPEG mode, loss weights
- checkpoint cadence, validation patience, monitored metric, output directory

The batch size must be even because each batch is split equally into cover and secret images. Input crop dimensions should be even; for JPEG simulation, dimensions should be divisible by 16.

### Precision modes

Set `precision` to one of:

- `float32`: standard IEEE FP32.
- `float16`: CUDA autocast + gradient scaling.
- `bfloat16`: BF16 autocast (device support is checked).
- `tf32`: FP32 tensors with NVIDIA TF32 math enabled where supported.
- `bfloat32`: accepted as an alias for IEEE FP32 because PyTorch does not define a separate bfloat32 tensor dtype. TF32 is a separate compute mode, not a dtype.

The invertible core is numerically sensitive. Validate round-trip error and training stability before selecting reduced precision for a long run.

## Training

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Set the three dataset folders in `config.yaml`, then run:

```bash
python train.py --config config.yaml
```

On startup, training automatically resumes from `results/checkpoints/latest.pt` when present and `training.resume: auto`. To force a fresh run:

```bash
python train.py --config config.yaml --resume no
```

To require an existing checkpoint:

```bash
python train.py --config config.yaml --resume yes
```

A checkpoint stores model, optimizer, scheduler, AMP scaler, epoch, best validation metric, early-stopping counter, configuration, and RNG states. Checkpoints are written atomically. Automatic resume continues from the last completed epoch checkpoint; if interrupted during an epoch before the next checkpoint is written, that unfinished epoch is repeated from its last saved epoch boundary.

## Output layout

```text
results/
├── checkpoints/
│   ├── latest.pt
│   ├── best.pt
│   └── epoch_0001.pt
├── metrics/
│   ├── metrics.csv
│   └── test_metrics.txt
├── plots/
│   ├── loss.png
│   ├── secret_psnr.png
│   ├── stego_psnr.png
│   └── secret_ssim.png
└── samples/
    └── epoch_0001/
        └── panel.png
```

## Tests and evaluation

Run the CPU sanity suite:

```bash
python test_fiih.py
```

The core inverse test should use `reveal_core()` for strict invertibility checks. The enhanced receiver path is intentionally not part of that guarantee.

Evaluate a trained checkpoint using the included `evaluate.py` or create a single-image demo using `demo.py`. These utilities reconstruct the model from the saved configuration.

## Research / implementation notes

- Resize attacks are resampled back onto the original pixel grid. Crop attacks retain the surviving crop in its original coordinate frame and return a validity mask; the receiver uses that mask and FIIH field filling to handle missing regions. This is an aligned crop-loss simulation, not recovery of information physically removed by a real crop. A real deployment must transmit crop/resize metadata and perform explicit geometric registration; missing pixels cannot be recovered by invertibility alone.
- Brightness/contrast/saturation attacks are clipped to the valid image range.
- JPEG simulation is differentiable; real JPEG is intended for evaluation and requires torchvision's JPEG codec support.
- This is an experimental research implementation. Performance gains from MSMA and the expanded robustness pipeline must be established through controlled ablations against the unmodified FIIH baseline.
