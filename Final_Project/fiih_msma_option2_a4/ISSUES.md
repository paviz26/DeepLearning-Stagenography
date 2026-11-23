# Model Performance Issues and Recommendations

This document records the code audit findings that may contribute to poor FIIH-MSMA performance, along with suggested diagnostics and fixes. These are hypotheses to investigate; controlled runs are needed to establish which issues dominate.

## Findings

### 1. Training attack distribution does not match the configured channel attack list

`train.py` routes training and `mixed` validation through the top-level `distortion` configuration whenever it is present. In the current `config.yaml`, that applies Gaussian noise, JPEG, and dropout independently in the same pass. It bypasses `channel.train_attacks`, which lists resize, crop, blur, brightness, contrast, and saturation as well. As a result, the training and validation labels can suggest broader attack coverage than is actually used.

**Suggestion:** Choose one attack configuration path. For per-attack training, sample one attack per example and log its type and strength. If combined attacks are intentional, configure and document their probabilities explicitly. Validate clean performance and each attack separately in addition to an aggregate score.

### 2. Stego clipping and attack strength may destroy the hidden signal

The model forms stego as `cover - residual` without constraining it to the valid image range. The attack functions later clamp stego to `[0, 1]`; values outside that range lose information. Multiple distortions in one pass can compound this loss.

**Suggestion:** Log residual RMS, stego range, and the fraction of stego values outside `[0, 1]` before transmission. Start with clean training, then introduce one mild attack at a time. Adjust the residual/stego formulation or attack strength if clipping is frequent.

### 3. Loss weighting may favor cover similarity over secret recovery

The current weights are `[50, 50, 1, 1]` for stego MSE, stego SSIM, recovery MSE, and recovery SSIM. This may overemphasize stego fidelity relative to secret recovery, especially under strong attacks, and encourage a small hiding residual.

**Suggestion:** Log each loss component and inspect their gradient contributions. Tune weights based on clean recovery first, then add robustness training. Compare a few weight settings while holding the data, seed, and attack schedule fixed.

### 4. Validation pairing can include self-pairs

Validation pairs images using a one-position roll. Near the end of a batch, this can pair an image with itself, which skews recovery metrics and saved examples.

**Suggestion:** Create a fixed derangement of validation indices so every cover is paired with a different secret. Reuse the same pairs for every validation run.

### 5. Early stopping and validation configuration need review

`min_delta` is measured in the monitored metric's units; with `val_secret_psnr_attacked`, `0.05` means 0.05 dB. A patience of 12 validations may stop training amid noisy attacked metrics. Also, `validate_every` is configured but the loop validates every epoch regardless.

**Suggestion:** Choose patience and `min_delta` from observed validation variability. Either implement `validate_every` or remove the unused setting. Track clean and attacked metrics independently when selecting checkpoints.

### 6. MSMA needs an ablation and magnitude checks

MSMA sums three sigmoid channel gates, yielding a multiplier from near 0 to near 3. It is used in each `phi`, `rho`, and `theta` subnet, across all invertible blocks. Although the final dense-block convolutions start at zero, the learned gates may amplify intermediate features.

**Suggestion:** Compare FIIH without MSMA, FIIH with MSMA, and FIIH with MSMA plus receiver enhancement under identical data, seeds, optimization, and attack schedules. Log activation and gradient magnitudes to detect instability.

## Recommended diagnostic order

1. Measure clean recovery and stego quality before channel attacks.
2. Log residual magnitude, pre-attack stego range/clipping, and each loss component.
3. Correct the attack sampling path and evaluate each attack independently.
4. Tune loss weights and attack strength based on those measurements.
5. Run controlled MSMA and receiver-enhancement ablations.

## Code paths reviewed

- `model.py`: FIIH hiding/reveal and stego sign convention.
- `msma.py`: Multi-Scale Median Attention.
- `train.py`: attack routing, validation pairing, and stopping logic.
- `distortions.py`: attack implementations and clipping.
- `metrics.py`: loss weighting and image metrics.
- `config.yaml`: active training and validation settings.
