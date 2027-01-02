#!/usr/bin/env bash
set -euo pipefail
cd /workspace/stock_act_pair
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in 0 1 2 3; do
 (while ! test -e "extra_$i.ready" && ! test -e stop_new_work; do /opt/stock-actor/bin/python -u code/extra_native.py "$PWD" "$i" 4 >>"logs/extra_native$i.log" 2>&1 || sleep 8; done)&
done
until test -e extended.ready; do test ! -e stop_new_work || exit 0; sleep 4; done
for mode in stock mixed turn; do
 test ! -e stop_new_work || exit 0
 /opt/stock-actor/bin/python -u code/train.py "$PWD" "$mode" --seed 22 --steps 9600 --save 9600 >"logs/train_${mode}_22_9600.log" 2>&1
done
touch replication.ready
wait
