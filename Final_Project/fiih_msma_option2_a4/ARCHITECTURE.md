# Architecture Reference — FIIH-MSMA Robust Option 2

## 1. End-to-end data flow

```text
SENDER
secret RGB ──> Haar DWT ──> split into u1/u2 (6 channels each)
                              │
                              ▼
                    N affine invertible blocks
                    ├── phi subnet: DenseBlock + MSMA
                    ├── rho subnet: DenseBlock + MSMA
                    └── theta subnet: DenseBlock + MSMA
                              │
                              ▼
                       Haar inverse DWT
                              │
                        residual S_e
                              │
cover RGB ────────────────────┴──> stego = cover - S_e
                                      │
                                      ▼
                            transmission channel
                  noise / dropout / JPEG / crop / resize /
                   blur / brightness / contrast / saturation
                                      │
                                      ▼
RECEIVER                       received stego + shared cover
                                      │
                             residual = cover - received
                                      │
                       mask-based field filling (if needed)
                                      │
                           optional pre-enhancer
                                      │
                           exact inverse FIIH core
                                      │
                           optional post-enhancer
                                      │
                               recovered secret
```

## 2. Invertible core

For each coupling block:

```text
u1' = u1 + phi(u2)
scale = exp(clamp * 2 * (sigmoid(rho(u1')) - 0.5))
u2' = u2 * scale + theta(u1')
```

Inverse:

```text
u2 = (u2' - theta(u1')) / scale
u1 = u1' - phi(u2)
```

MSMA is embedded inside each deterministic `phi`, `rho`, and `theta` DenseBlock after dense feature concatenation and before the final projection. It does not alter the coupling equations. Do not add stochastic layers, batch-dependent normalization, or mutable state to these subnetworks unless the inverse design is changed accordingly.

`FIIH.reveal_core()` is the exact inverse of `FIIH.hide()` up to floating-point numerical error. `FIIH.reveal()` wraps that core with optional receiver-side pre/post enhancers and is therefore not claimed to be the exact inverse when those enhancers have learned non-identity weights.

## 3. MSMA module

`msma.py` implements:

1. Global average, maximum, and median channel descriptors.
2. A shared 1x1-convolution MLP with reduction ratio and sigmoid gating.
3. Channel shuffle for inter-channel communication.
4. A depthwise 5x5 base transform followed by multi-scale depthwise spatial kernels (5x5, 1x7, 1x11 by default).
5. A 1x1 spatial projection and sigmoid spatial gate.

All operations preserve spatial and channel dimensions.

## 4. Receiver enhancement

`enhancement.py` provides residual pre- and post-enhancers. Their final convolutions are zero-initialized, so the initial transformation is identity. They are outside the invertible coupling core by design.

## 5. Transmission channel and alignment

`distortions.py` retains reference FIIH Gaussian noise, pixel dropout, field filling, and JPEG simulation. Option 2 adds:

- Resize: downsample then resample to the original tensor grid.
- Crop: preserve the surviving crop in its original coordinate frame and emit a validity mask; receiver field filling uses this mask.
- Blur, brightness, contrast, and saturation.

The paired cover is required by the FIIH residual protocol. Real systems changing geometry must carry transform metadata and explicitly register the received image to the cover. Missing image content cannot be recreated by an invertible transform.

## 6. Training and persistence

`train.py` reads `config.yaml`. Checkpoints contain model, optimizer, scheduler, AMP scaler, epoch, best metric, early-stopping counter, configuration, and RNG states. `latest.pt` is restored automatically when present and resume is set to `auto`. A keyboard interrupt writes a resumable checkpoint; the unfinished epoch's data iterator is restarted on resume, while its saved optimizer updates are retained.

Metrics, plots, samples, and checkpoints are written beneath `results/`.

## 7. Important files

| File | Responsibility |
|---|---|
| `model.py` | FIIH, dense coupling subnetworks, affine coupling and inverse |
| `msma.py` | Multi-Scale Median Attention |
| `enhancement.py` | Receiver-side residual enhancement |
| `wavelet.py` | Haar DWT / IWT |
| `distortions.py` | Original and extended channel attacks |
| `data.py` | Image folder, image-file, and text-manifest datasets |
| `metrics.py` | PSNR, SSIM, and FIIH loss |
| `train.py` | YAML-driven training, validation, checkpoints, resume, early stopping |
| `evaluate.py` | Clean and attack-grid evaluation |
| `demo.py` | Single cover/secret demonstration |
| `test_fiih.py` | Invertibility, attack, and training sanity tests |
