@echo off
REM Jiya: G_q = G + 8-bit quantization-aware training. Send the whole runs\G_q folder to Pavithra.
set S=--train-dir DIV2K_train_HR --val-dir DIV2K_valid_HR --blocks 12 --batch-size 4 --sqrt-lr --bf16
set F=--attack mixed --epochs 15 --crops-per-image 4 --lambdas 50 50 10 10 --save-every 0
set I=--init checkpoints/A0_clean.pt
python train.py %S% %F% %I% --attn cbam --swin --quant8 --out runs/G_q
python evaluate.py --ckpt runs/G_q/best.pt --data-dir DIV2K_test_HR_created --out runs/G_q/results.csv --viz-dir runs/G_q/eval_panels
