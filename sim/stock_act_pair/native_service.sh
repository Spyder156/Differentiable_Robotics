#!/usr/bin/env bash
set -euo pipefail
cd /workspace/stock_act_pair
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until test -f egl.ready; do sleep 5; done
# The first startup attempt predates system EGL; let its connection timeout drain.
while pgrep -f '^/opt/stock-actor/bin/python -u code/native.py' >/dev/null; do sleep 3; done
for shard in 0 1 2 3; do
  (
    for suffix in '' _extended; do
      opts=()
      if [[ -n "$suffix" ]]; then opts+=(--extended); fi
      while ! [[ -e "native_${shard}${suffix}.ready" || -e stop_new_work ]]; do
        /opt/stock-actor/bin/python -u code/native.py "$PWD" "$shard" 4 "${opts[@]}" >>"logs/native${shard}${suffix}.log" 2>&1 || sleep 8
      done
    done
  )&
done
wait
