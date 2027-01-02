#!/usr/bin/env bash
set -euo pipefail
cd /workspace/stock_act_pair
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while ! test -e data.ready; do sleep 4; done
for budget in 1200 3600; do
for seed in 11 22; do
for mode in stock mixed turn; do
test ! -e stop_new_work || exit 0
/opt/stock-actor/bin/python -u code/train.py "$PWD" "$mode" --seed "$seed" --steps "$budget" --save 400 1200 3600 >"logs/train_${mode}_${seed}_${budget}.log" 2>&1
done
done
done
touch training.ready
