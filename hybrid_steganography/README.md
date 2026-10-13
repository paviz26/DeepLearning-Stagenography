# Hybrid Steganography

This project scaffold matches the provided architecture for a hybrid steganography pipeline.

## CNN implementation

The preserved Mamba implementation is launched with `python main_mamba.py`.
The separate CNN implementation is launched with `python main_cnn.py`; run
`python main_cnn.py --smoke-test` first to check one prepared train/validation
batch and checkpoint/plot output, or `python main_cnn.py --verify-only` to
check model tensor shapes without loading data. CNN settings are in
`config_cnn.yaml`, and CNN outputs are written under `results_cnn/`.

The CNN data root defaults to `data_cnn/`. See
[`data_cnn/DATASET_LAYOUT.md`](data_cnn/DATASET_LAYOUT.md) for the preserved
train/validation/test mapping and pairing details. The CNN loader does not
augment, duplicate, or split images. It applies the original sorted-index/
modulo pairing rule within split-local pools, offset by one secret to avoid
self-pairs, and resizes in memory to the configured 128×128 model input size.
Training uses batches of up to eight.
The decoder emits tanh-range values in `[-1, 1]`; secret targets are mapped
to that range for training losses, and decoded outputs are mapped back to
`[0, 1]` before image metrics. Each run writes to a new directory under
`results_cnn/`. Use `python main_cnn.py --evaluate --checkpoint <path>` to load
and evaluate a specified CNN checkpoint against the test split.

Each cover and secret is converted to RGB, resized in memory to `128x128`
(configured by `data.image_size`) before tensor creation, and scaled to
`[0, 1]`. During training and validation, enabled Gaussian noise, blur, and
downsample/upsample distortions are applied to the stego image before the
robustness reconstruction loss is calculated. JPEG compression is disabled
and is not applied.

CNN runs automatically resume the active run from `results_cnn/active_run.json`.
Progress is checkpointed atomically every 10 training batches and after each
completed epoch. An interrupted run resumes from its last saved batch state
(replaying at most the unsaved interval), preserving optimizer and RNG state.
The terminal prints an epoch-start line and an `Epoch N complete` summary.

The reported `bpp_raw_rgb_payload` is calculated as
`(secret_channels * secret_height * secret_width * 8) / cover_pixels`; it
assumes an 8-bit-per-channel RGB secret and is a raw payload ratio, not a
compressed-file size or an empirical embedding-rate measurement. Stego PSNR
and SSIM compare clean stego to clean cover. Secret-recovery metrics are
reported separately for clean stego and the implemented Gaussian-noise, blur,
resize, and composite attacks. The existing decoder is retained, but its
additive residual-style blocks do not mathematically guarantee invertibility.
