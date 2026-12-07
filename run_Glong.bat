@echo off
REM Pavithra, overnight: final model trained longer (40 epochs).
REM If G_q beat G, keep --quant8 below. If G won, delete --quant8 from the train line.
set S=--train-dir DIV2K_train_HR --val-dir DIV2K_valid_HR --blocks 12 --batch-size 4 --sqrt-lr --bf16
set F=--attack mixed --epochs 40 --patience 10 --crops-per-image 4 --lambdas 50 50 10 10 --save-every 0
set I=--init checkpoints/A0_clean.pt
python train.py %S% %F% %I% --attn cbam --swin --quant8 --out runs/G_long
python evaluate.py --ckpt runs/G_long/best.pt --data-dir DIV2K_test_HR_created --out runs/G_long/results.csv --viz-dir runs/G_long/eval_panels
python compare.py --runs A0 A1 A10 B1 D1 D1b D1c G G_q G_long --baseline A0 --out comparison_all
