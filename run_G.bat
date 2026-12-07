@echo off
REM Pavithra: final model G = FIIH-12 + CBAM + Swin (no 8-bit training). About 3.5 hours.
set S=--train-dir DIV2K_train_HR --val-dir DIV2K_valid_HR --blocks 12 --batch-size 4 --sqrt-lr --bf16
set F=--attack mixed --epochs 15 --crops-per-image 4 --lambdas 50 50 10 10 --save-every 0
set I=--init checkpoints/A0_clean.pt
python train.py %S% %F% %I% --attn cbam --swin --out runs/G
python evaluate.py --ckpt runs/G/best.pt --data-dir DIV2K_test_HR_created --out runs/G/results.csv --viz-dir runs/G/eval_panels
