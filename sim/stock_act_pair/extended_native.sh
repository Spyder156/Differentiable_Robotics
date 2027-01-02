#!/usr/bin/env bash
set -euo pipefail
cd /workspace/stock_act_pair
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in 0 1 2 3; do
  (
  until test -e "native_$i.ready" || test -e stop_new_work; do sleep 10; done
  while ! test -e "native_${i}_extended.ready" && ! test -e stop_new_work; do
     /opt/stock-actor/bin/python -u code/native.py "$PWD" "$i" 4 --extended >>"logs/extended_native$i.log" 2>&1 || sleep 10
  done)&
done
wait
