# FIIH: Fully Invertible Image Hiding - PyTorch implementation

Re-implementation of *FIIH: Fully Invertible Image Hiding for Secure and Robust*
(Huang, Huo, Gan, He; arXiv 2407.17155) for DIV2K.

## How it works
- Only the **secret** image enters the network: Haar DWT -> split 12 channels into 6+6 ->
  16 invertible coupling blocks -> IWT -> residual `S_e`.
- `stego = cover - S_e`. The receiver computes `S_e = cover - stego`, runs the same network
  backwards and gets the secret. **The receiver must have the cover image** (paper: shared cover database).
- Training inserts a noise layer between hide and reveal: Gaussian noise (sigma 10/20/30 on the 0-255 scale),
  pixel dropout 0.1-0.9 with 9-field pixel filling at the receiver, JPEG QF 20/40/80
  (simulated JPEG first, then real libjpeg with a straight-through gradient).
- Loss: `50*MSE(stego,cover) + 50*(1-SSIM(stego,cover)) + MSE(rec,secret) + (1-SSIM(rec,secret))`.

## Files
| file | purpose |
|---|---|
| `model.py` | dense blocks, invertible block (paper eqs. 9-10 + exact inverse), `FIIH` |
| `wavelet.py` | Haar DWT / IWT |
| `distortions.py` | Gaussian, dropout, field filling, differentiable JPEG, real JPEG |
| `metrics.py` | PSNR, SSIM, loss |
| `data.py` | random-crop dataset (DIV2K, COCO, ...) |
| `train.py`, `evaluate.py`, `demo.py` | training, paper-style result table, single-pair demo |
| `test_fiih.py` | CPU sanity tests (no data needed) |

## Run on DIV2K
```
pip install -r requirements.txt
python test_fiih.py

# 1) clean model (paper Table I). DIV2K has 800 train images, so use many crops per image.
python train.py --train-dir DIV2K_train_HR --val-dir DIV2K_valid_HR --attack none --out runs/clean

# 2) robust models, fine-tuned from the clean one
python train.py --train-dir DIV2K_train_HR --val-dir DIV2K_valid_HR --attack mixed \
                --init runs/clean/last.pt --epochs 60 --out runs/mixed
# or one model per attack: --attack gaussian | dropout | jpeg

# 3) results table (clean, uint8, Gaussian, dropout, JPEG)
python evaluate.py --ckpt runs/mixed/best.pt --data-dir DIV2K_valid_HR

# 4) one image pair
python demo.py --ckpt runs/mixed/best.pt --cover a.png --secret b.png
```
The paper trains on 50k COCO crops and only *tests* on DIV2K. Training on DIV2K train alone
is supported and works with the same scripts; pass `--train-dir` with COCO to follow the paper exactly.

## Read this before trusting the numbers
1. **8-bit quantisation.** The paper's ~51 dB cover/stego and secret/recovery PSNR look like
   float-tensor results: the hidden residual is well below one gray level, so saving the stego
   as an 8-bit PNG destroys most of it. `evaluate.py` prints a `clean_uint8` row and `demo.py`
   compares float vs 8-bit. For a real pipeline you need to train with quantisation in the loop
   (rounding with a straight-through gradient) - a one-line change in `train.py` if you want it.
   The JPEG attack already rounds to 8-bit (real libjpeg), so JPEG results are realistic.
2. **Paper typos handled.** Eqs. 11-12 (inverse) are inconsistent with eqs. 9-10; the correct inverse is
   implemented and tested to machine precision. Eq. 15 should read MSE(secret, recovery).
3. **Unspecified details (my choices).** Haar wavelet; clamp 2.0 in the exponent scale (HiNet);
   one dropout sample per image drawn uniformly in 0.1-0.9; 4:2:0 chroma subsampling in simulated JPEG;
   whether the paper trains one model per attack or one for all is unclear (both are supported);
   "variance 10/20/30" is taken as std on the 0-255 scale (this reproduces the ~28 dB the paper reports at sigma=10).
4. **Not included:** the SRNet steganalysis experiment (paper Fig. 10) and the baselines (HiNet, RIIS, CRoSS, FMIN).
5. Exact paper numbers may not reproduce: no code was released, and the training schedule is only partly described.

## Config-driven robust extension (new)

See `RUN_ROBUST.md` and `config.yaml`. The original scripts remain available. The new scripts preserve the FIIH architecture and add resize, Gaussian blur, crop, brightness, contrast, saturation, and optional differentiable JPEG:

```bash
pip install -r requirements-robust.txt
# Edit data paths and hyperparameters in config.yaml
python train_config.py --config config.yaml
python evaluate_config.py --config config.yaml
```
