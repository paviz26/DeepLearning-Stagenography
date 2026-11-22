# MDF-FIIH Architecture: FIIH with MFI-Net-Inspired Multi-Level Dense Subnetworks

> **Purpose:** This document describes the architecture implemented by `model.py` in this repository. It is written as an implementation-audit reference: module names, tensor shapes, equations, initialization, execution order, and the boundaries of the invertibility guarantee are stated explicitly.
>
> **Important naming clarification:** `mfi_multilevel` is an **MFI-Net-inspired adaptation**, not a reproduction of the complete MFI-Net architecture. The implementation borrows the residual-dense feature extraction and UCB-inspired multi-level branch idea, adapts them to FIIH's shape-preserving coupling subnetworks, and retains FIIH's invertible transform and hiding protocol.

---

## 1. Architecture at a glance

MDF-FIIH retains the outer FIIH image-hiding pipeline and changes the feature extractor used inside each invertible coupling block.

- **Retained from FIIH:** Haar DWT/IWT, the 12-channel wavelet representation, 6+6 channel split, affine coupling equations, inverse equations, sequential coupling-block stack, and cover-minus-residual stego construction.
- **Added from the MFI-Net design direction:** a five-convolution residual-dense feature block (RDB), a UCB-inspired convolutional branch, and feature fusion.
- **Replacement boundary:** only the three coupling subnetworks `phi`, `rho`, and `theta` are replaced when `model.feature_mode: mfi_multilevel`.
- **Not changed:** the mathematical coupling equations. This is essential: the new feature extractor changes the learned functions inside the coupling block, not the algebra that makes the core invertible.

```text
SENDER
Secret RGB image (B, 3, H, W)
        |
        v
     Haar DWT
        |
        v
12 wavelet channels (B, 12, H/2, W/2)
        |
        v
Split into u1 and u2 (6 channels each)
        |
        v
 N sequential invertible coupling blocks
   each uses phi / rho / theta
   each subnet = MultiLevelDenseFeatureExtractor
        |
        v
Concatenate u1 and u2 (B, 12, H/2, W/2)
        |
        v
     Haar IWT
        |
        v
Hiding residual S_e (B, 3, H, W)
        |
        v
Stego = Cover - S_e                 [default sign="minus"]


RECEIVER
Original matching cover + received stego
        |
        v
Residual S_e = Cover - received stego
        |
        v
Optional dropout field filling (if a mask is supplied)
        |
        v
     Haar DWT
        |
        v
Split into u1 and u2
        |
        v
 N inverse coupling blocks, in reverse order
        |
        v
Concatenate and Haar IWT
        |
        v
Recovered secret RGB image
```

The receiver requires the **same original cover image** used by the sender. The architecture does not hide the secret independently of the cover and does not remove this protocol requirement.

## 2. FIIH outer transform and image-hiding protocol

### 2.1 Wavelet-domain transform

For an RGB secret tensor:

\[
x_s \in \mathbb{R}^{B \times 3 \times H \times W}
\]

`dwt()` applies a fixed 2×2 Haar discrete wavelet transform. It produces four subbands per input channel:

- `LL`: low-low frequency
- `HL`: high-low frequency
- `LH`: low-high frequency
- `HH`: high-high frequency

The four groups are concatenated on the channel dimension:

\[
z = \operatorname{DWT}(x_s)
\in \mathbb{R}^{B \times 12 \times H/2 \times W/2}
\]

The channel order in `wavelet.py` is `[LL | HL | LH | HH]`. The implementation then splits this tensor contiguously:

\[
z = [u_1, u_2], \qquad
u_1,u_2 \in \mathbb{R}^{B \times 6 \times H/2 \times W/2}
\]

The exact subband ordering and scaling in `wavelet.py` are part of the model definition. Changing one transform without changing and testing its inverse would invalidate reconstruction.

### 2.2 Coupling stack and hiding residual

`FIIH.blocks` is an ordered `nn.ModuleList` containing `model.blocks` instances of `InvBlock`. The default in `config.yaml` is 8 blocks for this MDF-FIIH configuration.

Each block transforms `(u1, u2)` while preserving their shapes. After the last block:

\[
S_e = \operatorname{IWT}(\operatorname{concat}(u_1^{N},u_2^{N}))
\]

`S_e` is the hiding residual, not the stego image itself.

For the default `sign: minus` protocol:

\[
I_{\text{stego}} = I_{\text{cover}} - S_e
\]

The receiver obtains the residual by:

\[
\widehat{S_e} = I_{\text{cover}} - I_{\text{stego, received}}
\]

For `sign: plus`, the code instead uses `stego = cover + S_e` and `residual = stego - cover`. The sign convention must match at both ends.

### 2.3 Sender/receiver API in `model.py`

| Method | Implemented responsibility |
|---|---|
| `hide(secret)` | DWT → split → forward coupling blocks → concatenate → IWT; returns `S_e`. |
| `make_stego(cover, s_e)` | Applies the configured plus/minus cover-residual convention. |
| `residual(cover, stego)` | Extracts the residual using the matching convention. |
| `receive_residual(...)` | Extracts residual and optionally fills dropped pixels when a mask is supplied. |
| `reveal_core(s_e)` | DWT → split → inverse blocks in reverse order → concatenate → IWT. |
| `reveal(s_e)` | Optional pre-enhancer → exact inverse core → optional post-enhancer. |
| `forward(cover, secret)` | Convenience clean round trip: hide, make stego, extract residual, reveal. |

`FIIH.forward()` does not itself simulate the transmission channel. The YAML training loop applies configured distortions between stego generation and receiver reconstruction.

---

## 3. Invertible coupling block

Each `InvBlock` operates on two tensors with six channels each. It owns three subnetworks:

- `phi`: maps `u2` to the channel shape of `u1`.
- `rho`: maps updated `u1` to the scale parameter for `u2`.
- `theta`: maps updated `u1` to the additive translation for `u2`.

### 3.1 Forward equations

The implemented forward transform is:

\[
u_1' = u_1 + \phi(u_2)
\]

\[
s = \rho(u_1')
\]

\[
a(s) = \exp\left(2c\left(\operatorname{sigmoid}(s)-\frac{1}{2}\right)\right)
\]

\[
u_2' = u_2 \odot a(s) + \theta(u_1')
\]

where:

- \(c\) is `model.clamp` (default 2.0),
- \(\odot\) denotes element-wise multiplication,
- `exp` makes the scale strictly positive,
- the scale's log-value is bounded to \([-c,c]\).

### 3.2 Exact inverse equations

The inverse must restore `u2` first, then restore `u1`:

\[
u_2 =
\frac{u_2' - \theta(u_1')}
{a(\rho(u_1'))}
\]

\[
u_1 = u_1' - \phi(u_2)
\]

The order is not interchangeable. In particular, `phi` in the inverse must receive the restored `u2`, not the transformed `u2'`.

### 3.3 Why changing the subnetworks does not change the coupling algebra

For exact inversion, `phi`, `rho`, and `theta` must be deterministic functions and the inverse must evaluate the same function with the same input. The MFI-inspired extractor is therefore designed to:

1. preserve input spatial height and width,
2. return the requested output channel count,
3. avoid batch-dependent running statistics,
4. use the same module weights and operations in forward and inverse.

The `mfi_multilevel` implementation uses GroupNorm in its UCB-inspired branch rather than BatchNorm. BatchNorm running-statistic behavior could make the function differ between training and evaluation modes, which is undesirable inside an analytically inverted coupling transform.

---

## 4. MFI-Net-inspired feature extractor

When `model.feature_mode: mfi_multilevel`, each of `phi`, `rho`, and `theta` is a separate `MultiLevelDenseFeatureExtractor`.

The three subnetworks have the same architecture pattern but independent parameters. They are not weight-shared.

For a subnetwork input:

\[
x \in \mathbb{R}^{B \times C_{\mathrm{in}} \times h \times w}
\]

the extractor computes two parallel feature paths:

1. `ResidualDenseFeatureBlock` (RDB)
2. `UpsamplingConvBranch` (UCB-inspired branch)

Their outputs are concatenated and passed through a fusion head. The final output is:

\[
f(x) \in \mathbb{R}^{B \times C_{\mathrm{out}} \times h \times w}
\]

### 4.1 Residual Dense Feature Block (RDB)

Class: `ResidualDenseFeatureBlock`

Configuration:
- exactly five convolutional layers in the block (four growth convolutions plus one projection convolution),
- `growth = model.growth` (default 16),
- 3×3 convolutions, stride 1, padding 1,
- PReLU activation after each of the four growth convolutions,
- local residual connection around the dense feature stack.

Let \(g\) be the growth width. The first four convolutions produce \(g\) channels each:

\[
q_1 = \operatorname{PReLU}(W_1 * x)
\]

\[
q_2 = \operatorname{PReLU}(W_2 * [x,q_1])
\]

\[
q_3 = \operatorname{PReLU}(W_3 * [x,q_1,q_2])
\]

\[
q_4 = \operatorname{PReLU}(W_4 * [x,q_1,q_2,q_3])
\]

where `[*]` denotes channel concatenation and `*` denotes convolution.

The concatenated feature tensor has \(C_{\mathrm{in}} + 4g\) channels:

\[
q = [x,q_1,q_2,q_3,q_4]
\]

A final 3×3 projection maps it back to \(C_{\mathrm{in}}\) channels:

\[
\operatorname{RDB}(x) = x + W_p * q
\]

This local residual addition means the RDB output has the same shape as its input.

**Implementation detail:** `project` is zero-initialized. Therefore, at initialization, `RDB(x) = x`. The four growth convolution layers use Kaiming initialization and zero biases. The PReLU is instantiated with `growth` learnable channel-wise parameters.

### 4.2 UCB-inspired convolution branch

Class: `UpsamplingConvBranch`

The code implements a shape-preserving, two-convolution branch inspired by the UCB concept. It is an adaptation for FIIH coupling subnets, not a claim that the complete original UCB implementation is reproduced.

For the input `x`:

\[
r_1 = \operatorname{LeakyReLU}
\left(\operatorname{GN}_1(W_1*x)\right)
\]

\[
r_2 = \operatorname{LeakyReLU}
\left(\operatorname{GN}_2(W_2*r_1)\right)
\]

\[
\operatorname{UCB}(x) = x +
\operatorname{Interpolate}(r_2,\operatorname{size}(x))
\]

Implementation details:
- two 3×3 convolutions,
- hidden width defaults to the input channel count,
- GroupNorm after each convolution,
- LeakyReLU with negative slope 0.2,
- bilinear interpolation to the exact input spatial size,
- `align_corners=False`,
- second convolution is zero-initialized.

The interpolation is explicitly targeted to `x.shape[-2:]`, so odd spatial dimensions do not cause a shape mismatch at the branch output. With the zero-initialized second convolution, this branch initially returns `x`.

**GroupNorm constraint:** the code sets the number of groups to `min(8, channels)`. The channel count must be divisible by this group count. The current FIIH coupling input width is six channels, for which the selected group count is six and is valid.

### 4.3 Feature fusion head

Class: `MultiLevelDenseFeatureExtractor`

The RDB and UCB branch outputs are concatenated along channels:

\[
m = [\operatorname{RDB}(x),\operatorname{UCB}(x)]
\]

The fusion head is:

```text
Conv2d(2*C_in -> C_out, kernel=3, padding=1)
PReLU(C_out)
Conv2d(C_out -> C_out, kernel=3, padding=1)
```

Thus:

\[
f(x) = W_2 * \operatorname{PReLU}(W_1 * m)
\]

All convolutions preserve spatial height and width. The last fusion convolution (`fuse[2]`) is zero-initialized, so the complete feature extractor initially returns zero regardless of the branch features:

\[
f(x) = 0 \quad \text{at initialization}
\]

This is intentional: it preserves FIIH's identity-start behavior for the coupling blocks. The first fusion convolution uses Kaiming initialization; its bias is zero.

### 4.4 Per-subnetwork channel dimensions

In the current FIIH implementation, each coupling half has six channels. Consequently:

| Subnetwork | Input channels | Output channels | Purpose |
|---|---:|---:|---|
| `phi` | 6 (`u2`) | 6 (`u1`) | Additive update of `u1` |
| `rho` | 6 (updated `u1`) | 6 | Scale logits for `u2` |
| `theta` | 6 (updated `u1`) | 6 | Additive translation for `u2` |

For the default `growth: 16`, the RDB's four growth layers each emit 16 channels. The dense concatenation entering its projection has:

\[
6 + 4(16) = 70 \text{ channels}
\]

The fusion input has \(2 \times 6 = 12\) channels. Each of `phi`, `rho`, and `theta` has its own RDB, UCB branch, and fusion head.

### 4.5 Feature extractor flow

```text
                 x (B, 6, h, w)
                       |
             +---------+---------+
             |                   |
             v                   v
      Residual Dense       UCB-inspired
      Feature Block         Conv Branch
             |                   |
       RDB(x), 6ch          UCB(x), 6ch
             |                   |
             +---------+---------+
                       |
                channel concat
                       |
                (B, 12, h, w)
                       |
                       v
               3x3 Conv: 12 -> 6
                       |
                     PReLU
                       |
                 3x3 Conv: 6 -> 6
                       |
                       v
                 f(x) (B, 6, h, w)
```

---

## 5. Initialization and identity behavior

The initialization is deliberately conservative.

| Component | Initialization | Initial behavior |
|---|---|---|
| RDB growth convolutions | Kaiming weights, zero biases | Learn dense features |
| RDB projection | All-zero weights and bias | RDB initially returns `x` |
| UCB first convolution | Kaiming weights, zero bias | Learns intermediate features |
| UCB second convolution | All-zero weights and bias | UCB initially returns `x` |
| Fusion first convolution | Kaiming weights, zero bias | Learns fused representation |
| Fusion final convolution | All-zero weights and bias | Entire feature extractor initially returns zero |

Because all three coupling subnetworks initially return zero:

\[
u_1'=u_1,\qquad
a(\rho(u_1'))=1,\qquad
u_2'=u_2
\]

Therefore each newly initialized coupling block starts as the identity transform. This helps prevent an abrupt destructive transform at the beginning of training.

This is an initialization property, not a guarantee that the learned network will remain the identity after training.

---

## 6. Configuration-to-code mapping

The relevant `config.yaml` fields map to the implementation as follows:

| YAML field | Code destination | Meaning |
|---|---|---|
| `model.feature_mode` | `FIIH` → `InvBlock` | `mfi_multilevel` selects the new extractor; `dense` selects the original FIIH `DenseBlock`. |
| `model.blocks` | `FIIH(n_blocks=...)` | Number of sequential invertible coupling blocks. |
| `model.growth` | `MultiLevelDenseFeatureExtractor` → RDB | Number of channels emitted by each RDB growth convolution. |
| `model.clamp` | `InvBlock._scale()` | Bounds the log-scale used in the affine coupling. |
| `model.sign` | `FIIH.make_stego()` / `residual()` | Selects cover-minus-residual or cover-plus-residual convention. |

`feature_mode: dense` retains the original `DenseBlock` implementation. The `mfi_multilevel` feature mode creates the RDB/UCB/fusion architecture described above.

### Checkpoint compatibility

The `dense` and `mfi_multilevel` subnetworks have different parameter shapes and module structures. Their weights are not directly interchangeable. Do not switch `feature_mode` while resuming an existing checkpoint unless an explicit conversion procedure is implemented and validated. Use a separate output/checkpoint directory for each architecture.

---

## 7. Precision and deterministic subnet execution

`InvBlock._sub()` optionally runs the coupling subnet under CUDA bfloat16 autocast when the model's `bf16` option is enabled and the input is on CUDA. The subnet output is cast back to the input tensor dtype before it is used by the coupling equations.

The affine coupling operations (addition, multiplication, exponential scale, and division) are consequently evaluated in the coupling tensor's dtype. In the YAML training implementation, the model/precision policy is configured separately; the `bf16` model flag is not the same setting as the top-level `training.precision`.

For auditing, distinguish:
- `model.bf16`: optional internal CUDA autocast behavior in `InvBlock._sub()`.
- `training.precision`: training-loop precision policy in `train_yaml.py`.

Do not assume these switches are synonymous.

---

## 8. What is and is not mathematically invertible

### 8.1 Exact inverse boundary

The following core path is designed to be algebraically invertible:

```text
DWT -> forward coupling blocks -> IWT
```

Its inverse is:

```text
DWT -> inverse coupling blocks in reverse order -> IWT
```

The learned `phi`, `rho`, and `theta` functions do not need to be individually invertible. The affine coupling construction supplies the inverse, provided each subnet is deterministic and is evaluated consistently.

### 8.2 Transmission channel

Noise, JPEG quantization, pixel dropout, clipping, or other channel distortions can destroy information. The inverse coupling equations cannot mathematically restore information that the channel has removed.

For dropout, the implementation can use a known mask and `field_fill` to estimate missing residual values from neighboring fields. This is a recovery heuristic, not an exact inverse of dropout.

### 8.3 Optional receiver enhancers

When `enhance=True`, `FIIH` creates two receiver-side `Enhancer` modules:
- `pre`: applied to the received residual before `reveal_core()`.
- `post`: applied to the recovered image after `reveal_core()`.

These are outside the invertible coupling core. With enhancers enabled, the full `reveal()` path is not strictly the algebraic inverse of `hide()`. `reveal_core()` remains the direct inverse-core method.

---

## 9. Audit checklist

Use this checklist when reviewing modifications to the implementation.

### Wavelet and data flow
- [ ] `dwt()` maps RGB `(B,3,H,W)` to `(B,12,H/2,W/2)`.
- [ ] DWT subband order remains `[LL | HL | LH | HH]`.
- [ ] `iwt()` is the matching inverse of `dwt()`.
- [ ] The 12 channels are split into the first six (`u1`) and last six (`u2`).
- [ ] The cover sign convention is consistent between `make_stego()` and `residual()`.

### Coupling block
- [ ] Forward uses `u1' = u1 + phi(u2)`.
- [ ] Scale is `exp(clamp * 2 * (sigmoid(rho(u1')) - 0.5))`.
- [ ] Forward uses `u2' = u2 * scale + theta(u1')`.
- [ ] Inverse restores `u2` before restoring `u1`.
- [ ] Inverse evaluates `theta`, `rho`, and `phi` on the correct forward-equivalent inputs.
- [ ] Coupling subnetworks are deterministic and shape-preserving.

### MFI-inspired feature extractor
- [ ] Each of `phi`, `rho`, and `theta` owns an independent `MultiLevelDenseFeatureExtractor`.
- [ ] RDB uses four dense growth convolutions and one projection convolution.
- [ ] Dense concatenations include the input and all preceding growth features.
- [ ] RDB projection returns to the original channel count and is added residually.
- [ ] UCB-inspired branch uses two convolutions, GroupNorm, LeakyReLU, and exact-size interpolation.
- [ ] RDB and UCB outputs are concatenated along channels.
- [ ] Fusion head maps `2*C_in` to `C_out` without changing spatial dimensions.
- [ ] Final projection layers are zero-initialized as described.

### Validation
- [ ] Test `hide()` followed by `reveal_core()` on random tensors in float64 and measure max absolute reconstruction error.
- [ ] Test multiple blocks, not only a single block.
- [ ] Test odd and even spatial sizes supported by the DWT and data pipeline.
- [ ] Test the configured training precision separately from strict float64 inverse tests.
- [ ] Confirm checkpoint metadata records `feature_mode`, `growth`, `blocks`, and `clamp`.
- [ ] Keep `dense` and `mfi_multilevel` checkpoints in separate directories.

Suggested core numerical check:

```python
model = FIIH(
    n_blocks=8,
    feature_mode="mfi_multilevel",
    growth=16,
).double().eval()

secret = torch.randn(2, 3, 128, 128, dtype=torch.float64)
encoded_residual = model.hide(secret)
recovered = model.reveal_core(encoded_residual)

max_error = (secret - recovered).abs().max().item()
print("max absolute inverse error:", max_error)
```

For a strict mathematical-inverse test, use `reveal_core()`, not `reveal()` with optional learned enhancers enabled.

---

## 10. Source files to inspect during an audit

| File | Architecture responsibility |
|---|---|
| `model.py` | `ResidualDenseFeatureBlock`, `UpsamplingConvBranch`, `MultiLevelDenseFeatureExtractor`, `InvBlock`, `FIIH`, and `build_model`. |
| `wavelet.py` | Fixed Haar DWT/IWT operations and subband ordering. |
| `modules.py` | Optional attention, Swin, gating, and receiver enhancer components retained from the base implementation. |
| `config.yaml` | Active model configuration, data paths, precision, training, and distortion settings. |
| `train_yaml.py` | Model construction, precision policy, optimization, checkpoint save/resume, and training-time attack placement. |
| `distortions.py` | Training-time distortions and dropout field filling. |
| `test_hybrid.py` | Focused tests for MDF-FIIH inversion, field filling, and attack dispatch. |

**Audit scope note:** this document explains the architecture implemented in the supplied code. It does not establish that the adapted network is identical to the original MFI-Net paper architecture, nor does it claim a performance improvement without controlled experimental results.
