#!/usr/bin/env bash
set -euo pipefail
cd /workspace/stock_act_pair
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=/opt/stock-actor/bin/python
until test -e training.ready; do test ! -e stop_new_work || exit 0; sleep 4; done
for budget in 9600 24000; do
  for mode in stock mixed turn; do
    test ! -e stop_new_work || exit 0
    "$p" -u code/train.py "$PWD" "$mode" --seed 11 --steps "$budget" --save "$budget" >"logs/train_${mode}_11_${budget}.log" 2>&1
  done
done
test ! -e stop_new_work || exit 0
s=$("$p" -c "import json; print(json.load(open('models/turn_11_24000.json'))['training_gpu_seconds'])")
"$p" -u code/train.py "$PWD" stock --seed 11 --steps 300000 --save --match-seconds "$s" >logs/time_match.log 2>&1
touch extended.ready
