# Architecture Reference — FIIH

> **Purpose:** This document is the architectural reference for developers and AI coding agents modifying this repository. Read it before changing the hiding/recovery model, its coupling blocks, wavelet transforms, or optional experiment modules.
>
> **Implementation source of truth:** `model.py`, `modules.py`, and `wavelet.py`. If this document and the code disagree, inspect the implementation and update this document in the same change.

## 1. Project overview

This repository implements **Fully Invertible Image Hiding (FIIH)** in PyTorch. It hides a secret RGB image in a cover RGB image by encoding the secret into a residual and subtracting that residual from the cover.

The central design is an invertible neural network (INN):

1. Transform the secret image with a 2-D Haar Discrete Wavelet Transform (DWT).
2. Split the resulting 12 channels into two 6-channel tensors.
3. Pass those tensors through a sequence of affine/additive coupling blocks.
4. Concatenate the transformed tensors and apply the inverse wavelet transform (IWT), producing the hiding residual `S_e`.
5. Form the stego image as `cover - S_e` (default FIIH sign convention).
6. At the receiver, recover the residual from the known cover and received stego, then run the same coupling blocks in reverse to reconstruct the secret.

**Important protocol constraint:** the receiver needs the original cover image. The cover is not fed into the invertible core; it is required to calculate the residual from the received stego. This matches the shared-cover assumption described in the project README.

## 2. End-to-end data flow

```text
SENDER
secret RGB (B, 3, H, W)
        |
        v
   Haar DWT
        |  (B, 12, H/2, W/2)
        v
 split channels: u1 = first 6, u2 = last 6
        |
        v
 InvBlock 1 -> InvBlock 2 -> ... -> InvBlock N
        |  (u1, u2), each (B, 6, H/2, W/2)
        v
 concatenate u1/u2 -> 12 channels
        |
        v
      Haar IWT
        |
        v
 hiding residual S_e (B, 3, H, W)
        |
        +-------------------------+
                                  |
cover RGB ---------------------- (-) ---> stego = cover - S_e
                                  |
                                  v
                           transmission/attack
                                  |
RECEIVER                          v
cover RGB + received stego
        |
        v
received residual = cover - received_stego
        |
        v
optional dropout field filling
        |
        v
optional PRIS pre-enhancer
        |
        v
 DWT -> split -> InvBlock N^-1 -> ... -> InvBlock 1^-1
        |
        v
 concatenate -> IWT
        |
        v
 optional PRIS post-enhancer
        |
        v
 recovered secret RGB
```

`FIIH.forward(cover, secret)` is a clean, in-memory round trip: it hides the secret, constructs a stego image, extracts the residual again, and reveals it. It does not itself apply a transmission attack. Training and evaluation explicitly call the transmission/distortion functions between hiding and revealing.

## 3. Tensor shapes and conventions

Assuming an RGB input and dimensions divisible by two:

| Stage | Tensor | Shape |
|---|---|---|
| Input secret | `secret` | `(B, 3, H, W)` |
| After DWT | `z` | `(B, 12, H/2, W/2)` |
| First coupling half | `u1` | `(B, 6, H/2, W/2)` |
| Second coupling half | `u2` | `(B, 6, H/2, W/2)` |
| After coupling stack | `cat(u1, u2)` | `(B, 12, H/2, W/2)` |
| After IWT | `S_e` | `(B, 3, H, W)` |
| Stego | `cover ± S_e` | `(B, 3, H, W)` |
| Recovered secret | `rec` | `(B, 3, H, W)` |

- Image tensors are channel-first (`NCHW`).
- The data pipeline converts RGB image values to `float32` in `[0, 1]`.
- DWT channel order is `[LL | HL | LH | HH]`, with each subband containing the original number of channels.
- The coupling split is a further split of the 12 DWT channels into two contiguous 6-channel groups.
- Spatial dimensions must be compatible with the DWT/IWT factor of two. The Swin add-on pads its internal feature map to its window size and crops it back.

## 4. Wavelet transform (`wavelet.py`)

### DWT

`dwt(x)` maps `(B, C, H, W)` to `(B, 4C, H/2, W/2)` using the four 2×2 Haar subbands:

- `LL`: low/low
- `HL`: high/low
- `LH`: low/high
- `HH`: high/high

The implementation uses fixed arithmetic, not learned convolutional filters. It concatenates the subbands along the channel axis in the order above.

### IWT

`iwt(x)` reconstructs the original spatial resolution from the four subband groups. It is the algebraic inverse of `dwt`; the tests check the DWT→IWT round trip to numerical precision.

**Modification rule:** do not change subband ordering, scaling, signs, or channel grouping in only one transform. Any wavelet change must update both directions and retain a round-trip test. A change here affects every checkpoint and the full invertibility guarantee.

## 5. Invertible core (`model.py`)

### 5.1 `FIIH`

`FIIH` owns:

- `blocks`: an ordered `nn.ModuleList` of `n_blocks` `InvBlock` instances.
- `sign`: `"minus"` (default FIIH) or `"plus"` (FIIH+).
- Optional receiver-side `pre` and `post` `Enhancer` modules.

Main methods:

| Method | Responsibility |
|---|---|
| `hide(secret)` | DWT, channel split, forward through all coupling blocks, concatenate and IWT. Returns `S_e`. |
| `make_stego(cover, s_e)` | Builds stego using the selected sign convention. |
| `residual(cover, stego)` | Extracts the residual using the matching sign convention. |
| `receive_residual(cover, received, mask, fill_iters)` | Extracts the residual and optionally fills dropped pixels. |
| `reveal_core(s_e)` | Exact inverse of `hide`, without enhancement modules. |
| `reveal(s_e)` | Optional pre-enhancement, inverse core, optional post-enhancement. |
| `forward(cover, secret)` | Convenience clean hide/stego/reveal path. |

For `"minus"`:
- Sender: `stego = cover - S_e`
- Receiver: `S_e = cover - received_stego`

For `"plus"`:
- Sender: `stego = cover + S_e`
- Receiver: `S_e = received_stego - cover`

Always use the model methods rather than duplicating this sign logic elsewhere.

### 5.2 `InvBlock`: affine/additive coupling

Each block receives two feature tensors `u1` and `u2`, each with 6 channels by default. It contains three learned subnetworks:

- `phi`: maps `u2` to a `u1`-sized tensor.
- `rho`: maps updated `u1` to a `u2`-sized scale parameter.
- `theta`: maps updated `u1` to a `u2`-sized additive translation.

Forward equations:

```text
u1' = u1 + phi(u2)
scale = exp(clamp * 2 * (sigmoid(rho(u1')) - 0.5))
u2' = u2 * scale + theta(u1')
```

The scale is strictly positive because it is an exponential. With the configured clamp of `2.0`, its log-scale is bounded to `[-2, 2]`.

Exact inverse equations (the order is essential):

```text
u2 = (u2' - theta(u1')) / scale(rho(u1'))
u1 = u1' - phi(u2)
```

The inverse first restores `u2`, then uses that restored `u2` to restore `u1`. Do not compute the inverse in forward order, substitute a different intermediate tensor, or change the equations without deriving and testing the mathematical inverse.

**Paper implementation note:** the code documents a correction to inconsistent printed inverse equations in the referenced paper. The implemented inverse above is the one consistent with the forward equations and is tested numerically.

### 5.3 Dense subnetworks (`DenseBlock`)

Each of `phi`, `rho`, and `theta` is a five-convolution dense block:

| Layer | Input channels | Output channels | Input to convolution |
|---|---:|---:|---|
| `c1` | `c_in` | `gc` (default 32) | `x` |
| `c2` | `c_in + gc` | `gc` | concat(`x`, `x1`) |
| `c3` | `c_in + 2gc` | `gc` | concat(`x`, `x1`, `x2`) |
| `c4` | `c_in + 3gc` | `gc` | concat(`x`, `x1`, `x2`, `x3`) |
| `c5` | `c_in + 4gc` | `c_out` | concat(`x`, `x1`, `x2`, `x3`, `x4`) |

- `c1`–`c4` use 3×3 convolutions, stride 1, padding 1, followed by LeakyReLU with slope `0.2`.
- The first four convolution weights use Kaiming initialization and are scaled by `0.1`; their biases are zero.
- The final convolution `c5` is initialized to all zeros. Consequently, each dense subnet initially returns zero and each coupling block initially acts as the identity.
- Optional Swin processing is applied to `x4`, before concatenation.
- Optional attention is applied to the concatenated dense feature tensor, immediately before `c5`.

The dense block preserves spatial dimensions.

## 6. Optional model variants (`modules.py`)

All optional modules are disabled by default. The attention and Swin modules are inserted inside `phi`, `rho`, and `theta`; they therefore remain part of the deterministic coupling functions whose outputs are reused by the inverse.

### A1 — CBAM (`attn="cbam"`)

Applied to the concatenated dense feature tensor before the final convolution:

1. Channel attention: shared MLP applied to adaptive average- and max-pooled descriptors; summed and passed through sigmoid.
2. Feature channels are reweighted.
3. Spatial attention: channel mean and maximum maps are concatenated, processed by a 7×7 convolution and sigmoid.
4. Features are spatially reweighted.

### A10 — Triplet Attention (`attn="triplet"`)

Three branches model interactions across different dimension pairs:

- `(C, W)` branch, using a tensor permutation.
- `(H, C)` branch, using a tensor permutation.
- `(H, W)` branch on the original layout.

Each branch uses channel max/mean pooling followed by a 7×7 convolution and sigmoid. The three outputs are averaged. This implementation intentionally omits BatchNorm in the attention gate so that forward and inverse calls use the same function rather than batch-dependent statistics.

### B1 — Swin pair (`swin=True`)

Applied to the fourth dense feature map `x4`:

- A regular window multi-head self-attention layer (W-MSA).
- A shifted-window multi-head self-attention layer (SW-MSA), with shift equal to half the window size.
- Each layer has LayerNorm, attention residual, and an MLP residual.
- Window attention uses learned relative-position bias.
- Defaults: 4 heads, window size 8, MLP ratio 2.
- Feature maps are reflect-padded to a window-size multiple and cropped back to their original dimensions.

The Swin pair is inside the coupling subnet; it is not a separate encoder/decoder stage.

### Gated identity initialization

`Gated` wraps optional attention/Swin modules with:

```text
y = x + g * (module(x) - x)
```

`g` is a learned scalar initialized to zero. At initialization the wrapped module is exactly an identity mapping, allowing an optional variant to load a baseline checkpoint and initially compute the same function. Training can learn a non-zero gate.

### D1 — PRIS-style receiver enhancement (`enhance=True`)

Creates two independent `Enhancer` modules outside the invertible core:

- `pre`: processes the received residual before `reveal_core`.
- `post`: processes the reconstructed secret after `reveal_core`.

Each enhancer is a small residual CNN: 3×3 convolutions, width 32 by default, LeakyReLU(0.2), and a final 3-channel convolution. The final convolution is zero-initialized, so each enhancer initially computes the identity.

**Important distinction:** the coupling core remains mathematically invertible, but the complete `reveal()` path with learned pre/post enhancers is not the strict inverse of `hide()`. Do not describe D1's complete pipeline as exactly invertible. `reveal_core()` is the exact inverse path.

## 7. Precision behavior

`bf16=True` enables bfloat16 autocast for the dense subnetworks on CUDA only. Each subnet output is converted back to float32 before coupling arithmetic. The add, multiply, exponential scale, and division in the coupling equations therefore run in float32. Wavelet operations also remain in the normal input precision (training code is responsible for the surrounding precision policy).

Do not move the coupling arithmetic wholesale into reduced precision without testing inverse error and numerical stability. CPU execution does not use this CUDA autocast branch.

## 8. Training objective and transmission simulation

The training loop is in `train.py`; distortion/transmission behavior is in `distortions.py`; objective and image metrics are in `metrics.py`.

The documented objective is:

```text
L = 50 * MSE(stego, cover)
  + 50 * (1 - SSIM(stego, cover))
  +      MSE(recovered, secret)
  +      (1 - SSIM(recovered, secret))
```

The training path is conceptually:

```text
S_e = model.hide(secret)
stego = model.make_stego(cover, S_e)
received, mask = transmit(stego, attack, strength, ...)
received_residual = model.receive_residual(cover, received, mask, fill_iters)
recovered = model.reveal(received_residual)
loss = fiih_loss(cover, stego, secret, recovered)
```

Supported transmission paths described by the project include:

- Gaussian noise (strengths expressed on the 0–255 scale; the README describes sigma 10/20/30).
- Pixel dropout (random dropout ratios; dropped locations can be inferred from the mask and filled from 3×3 neighbourhood information).
- JPEG compression (differentiable simulation for training and real libjpeg path for evaluation).
- No attack / clean transmission.

The exact attack implementation and gradient behavior live in `distortions.py`; consult that file before changing attack semantics.

## 9. Checkpoints, configuration, and model construction

`build_model(args)` in `model.py` constructs the architecture from saved training arguments. It uses defaults for keys absent from older checkpoints:

- `blocks`: 16
- `clamp`: 2.0
- `sign`: `"minus"`
- `attn`: `"none"`
- `swin`: `False`
- `enhance`: `False`
- `bf16`: `False`

The training CLI may override the number of blocks (the README's common experiment setting is 12). Always reconstruct evaluation/demo models from checkpoint arguments using `build_model`; do not silently instantiate a different architecture.

Optional modules add parameters. The README's experiment workflow loads baseline weights into variants with `strict=False`, because variant-only parameters are absent from the baseline checkpoint. The zero-initialized gates/final enhancer convolutions are designed to make the initial variant behavior match the baseline. Inspect missing/unexpected keys when loading and do not use `strict=False` to conceal unrelated checkpoint incompatibilities.

## 10. Repository map

| File | Responsibility |
|---|---|
| `model.py` | `DenseBlock`, `InvBlock`, `FIIH`, and `build_model`; core architecture and hide/reveal logic. |
| `modules.py` | `Gated`, CBAM, Triplet Attention, Swin window-attention pair, and receiver enhancers. |
| `wavelet.py` | Fixed Haar DWT and IWT. |
| `distortions.py` | Gaussian noise, dropout, field filling, JPEG simulation/real JPEG, transmission wrapper. |
| `metrics.py` | PSNR, SSIM, and FIIH loss. |
| `data.py` | Image loading and random/fixed crop dataset utilities. |
| `train.py` | Training CLI, model construction, optimization, validation, and checkpoint saving. |
| `evaluate.py` | Evaluation over clean and attacked conditions. |
| `demo.py` | Single cover/secret demonstration. |
| `test_fiih.py` | CPU sanity tests, invertibility tests, variant tests, and smoke tests. |
| `profile_models.py` | Model profiling utilities. |
| `plots.py`, `viz.py` | Result plotting and visual panels. |

## 11. Safe modification guidelines for coding agents

### Changes that must preserve the core contract

Unless the task explicitly requests a new hiding protocol, preserve all of the following:

1. `hide(secret)` returns a residual with the same RGB shape and spatial dimensions as `secret`.
2. `reveal_core(hide(secret))` reconstructs `secret` within numerical tolerance.
3. Every coupling block's inverse exactly reverses its forward operation, in reverse block order.
4. `phi`, `rho`, and `theta` remain deterministic functions of their input for a given model state. Avoid batch-statistic-dependent or stochastic operations in these paths unless the inverse design explicitly accounts for them.
5. DWT and IWT remain paired exact inverses and preserve the documented subband/channel ordering.
6. The selected `sign` convention is used consistently by both `make_stego` and `residual`.
7. Optional additions inside coupling subnets must be the same functions in forward and inverse calls.
8. Receiver-side enhancement must remain outside `reveal_core` unless its inverse is explicitly derived.

### Before changing architecture

- Read `model.py`, `modules.py`, and `wavelet.py` in full.
- Identify whether the requested change is inside the invertible core, around the transmission channel, or in receiver-side post-processing.
- State expected input/output shapes and whether the change adds parameters or changes checkpoint compatibility.
- Preserve baseline behavior when an optional experiment is disabled.
- If adding an optional variant, prefer an explicit CLI/config flag, disabled by default, with a clear checkpoint argument saved by training.
- If baseline initialization is intended, use an identity/zero-initialized residual or gate and test equivalence against a baseline checkpoint.
- Do not change the default architecture or existing experiment flags as an incidental cleanup.

### Required validation after model changes

Run from the `fiih/` directory:

```bash
python test_fiih.py
```

At minimum, retain or add tests for:

- DWT→IWT reconstruction.
- `reveal_core(hide(secret))` round-trip error.
- Invertibility with each supported attention/Swin option enabled and active.
- Odd/non-window-multiple feature dimensions when changing Swin or padding logic.
- Baseline checkpoint → optional variant initial-output equivalence.
- Forward/backward training smoke test for every new branch.
- Shape, finite-value, and gradient checks for modified attack/recovery paths.

Use float64 for strict coupling inverse tests where practical, and also test the normal float32 training/inference path. Do not rely only on a falling training loss as evidence that an invertible change is correct.

## 12. Known limitations and interpretation cautions

- **Cover dependency:** the receiver needs the matching original cover image to calculate the hidden residual.
- **8-bit storage:** the residual may be much smaller than one 8-bit intensity level. Saving stego as an ordinary 8-bit PNG can destroy information; the README explicitly calls out the `clean_uint8` evaluation. A real deployment must define its quantization/storage/channel assumptions and train/evaluate accordingly.
- **Enhancement vs invertibility:** D1 receiver enhancers improve robustness but are not part of the exact inverse mapping.
- **Paper reproduction:** the README identifies several implementation choices where the paper leaves details unspecified and notes that exact paper numbers may not reproduce.
- **Scope:** the README says the SRNet steganalysis experiment and several comparison baselines are not included.

## 13. Quick reference

| Concept | Location |
|---|---|
| Core forward/inverse equations | `model.py` → `InvBlock.forward` / `InvBlock.inverse` |
| Dense subnet architecture | `model.py` → `DenseBlock` |
| Full hide/reveal path | `model.py` → `FIIH` |
| Wavelet decomposition/reconstruction | `wavelet.py` → `dwt` / `iwt` |
| Attention and Swin variants | `modules.py` |
| PRIS-style enhancement | `modules.py` → `Enhancer`; `model.py` → `FIIH.reveal` |
| Loss and metrics | `metrics.py` |
| Attack/channel behavior | `distortions.py` |
| CLI and checkpoint arguments | `train.py`, `evaluate.py`, `demo.py` |
| Architecture/invertibility tests | `test_fiih.py` |

---
*This document describes the implementation in this repository, not an abstract or idealized version of FIIH. Keep it synchronized with code changes.*

## 14. MDF-FIIH multi-level dense feature variant

The YAML-driven implementation adds `feature_mode="mfi_multilevel"` as an optional
replacement for the internal `phi`, `rho`, and `theta` subnetworks of each coupling
block. The FIIH data protocol, DWT/IWT, affine coupling equations, shared forward/reverse
parameters, cover subtraction, and receiver residual extraction are unchanged.

Each MDF subnetwork fuses:

- `ResidualDenseFeatureBlock`: five convolutional layers with dense concatenation,
  PReLU activations, and a residual projection.
- `UpsamplingConvBranch`: two convolutional stages with GroupNorm and LeakyReLU,
  followed by explicit interpolation to the input spatial size.
- Channel concatenation and a convolutional fusion projection.

GroupNorm is used instead of BatchNorm in the coupling subnetworks so their mapping is
independent of batch composition and identical in training/evaluation modes. The final
fusion projection is zero-initialised, so a newly constructed MDF-FIIH starts with the
same identity coupling behavior as the original zero-initialised FIIH subnetworks. The
feature mode changes parameter names/shapes; do not load dense-mode checkpoints strictly
into MDF mode or share an output directory between the two architectures.

### YAML training entry point

`train_yaml.py` reads `config.yaml`, supports independent cover/secret directories for
train/validation/test, and writes `results/{checkpoints,metrics,plots,samples}`. It
automatically restores `results/checkpoints/last.pt` when enabled. Checkpoints contain
model, optimizer, scheduler, scaler, epoch, and early-stopping state and are loaded with
`map_location` set to the selected device. This permits CPU/CUDA migration on resume.

Supported precision values are `float32`, `float16`, and `bfloat16` (PyTorch has no
`bfloat32` dtype). FP16 uses GradScaler on CUDA; CPU FP16 is rejected. Coupling arithmetic
is kept in FP32 under autocast. The YAML distortion dispatcher samples one enabled attack
per batch using the child probabilities as relative weights. Dropout receiver filling
supports four-field (`field_size: 4`) and nine-field (`field_size: 9`) neighborhoods.
