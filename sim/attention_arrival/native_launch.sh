#!/usr/bin/env bash
set -euo pipefail
base=/workspace/attention_native; root=/workspace/attention_arrival
mkdir -p "$root/logs" "$root/completed"
cd "$root"
exec 8>engines.lock; flock -n 8 || exit 0
until [[ -S "$base/pi.sock" && -s "$base/models/two_11.pt" && -f "$base/code/sim_checked.py" && -x /opt/aktok_recovery_sim/venv/bin/python && -d /opt/aktok_recovery_sim/LIBERO/libero/libero/assets ]];do sleep 3;done
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$base/cfg" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$root/code:$base/code"
py=/opt/aktok_openpi_recovery/venv/bin/python
workers=${ARRIVAL_WIDTH:-10}
for attempt in $(seq 1 8);do
  pids=();rc=0
  for ((i=0;i<workers;i++)); do
    "$py" -u code/native.py --slot "$i" >>"logs/slot_$i.log" 2>&1 & pids+=("$!")
  done
  for p in "${pids[@]}";do wait "$p" || rc=1;done
  count=$(find completed -type f | wc -l)
  if [[ $count == 202 ]];then touch native.complete;exit 0;fi
  date -u; echo "Retry $attempt after $count/202 groups (child code $rc)";sleep 4
done
exit 1
