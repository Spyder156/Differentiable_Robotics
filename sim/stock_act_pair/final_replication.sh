#!/usr/bin/env bash
set -euo pipefail
cd /workspace/stock_act_pair
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=/opt/stock-actor/bin/python
until test -s parity/latency.json; do test ! -e stop_new_work || exit 0; sleep 6; done
for m in stock mixed turn; do
  test ! -e stop_new_work || exit 0
  "$p" -u code/train.py "$PWD" "$m" --seed 22 --steps 24000 --save 24000 >"logs/train_${m}_22_24000.log" 2>&1
done
s=$("$p" -c "import json;print(json.load(open('models/turn_22_24000.json'))['training_gpu_seconds'])")
"$p" -u code/train.py "$PWD" stock --seed 22 --steps 300000 --save --match-seconds "$s" >logs/time_match22.log 2>&1
touch final_fits.ready
for j in 0 1 2 3; do
 (while ! test -e "final_$j.ready" && ! test -e stop_new_work; do "$p" -u code/final_replication.py "$j" >>"logs/final_native$j.log" 2>&1 || sleep 10; done)&
done
wait
