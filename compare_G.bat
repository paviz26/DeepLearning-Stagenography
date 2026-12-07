@echo off
REM Pavithra, evening: after runs\G and runs\G_q both have results.csv
python compare.py --runs A0 A1 B1 G G_q --baseline A0 --out comparison_final
