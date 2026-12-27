#!/bin/bash
set -euo pipefail
h=${1:?HDD root}
host=${2:?worker host}
port=${3:?SSH port}
key=${4:?SSH key}
p=${PYTHON:-python}
repo=$(git rev-parse --show-toplevel);work="$h/dec28_timing_values";old="$h/dec28_timing_tree";r=/dev/shm/dec28_timing_values
ss=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -i "$key" -p "$port" "$host")
transport="ssh -o BatchMode=yes -i $key -p $port"
until [[ -s "$work/train_small.npz" ]];do sleep 20;done
if [[ ! -s "$work/values_lock.json" ]];then
 if [[ ! -s "$work/train_new.npz" ]];then cp --reflink=auto "$work/train_small.npz" "$work/train_new.npz";fi
 rsync -rt -e "$transport" "$repo/sim/dec28_timing_values/values.py" "$work/train_new.npz" "$old/val_small.npz" "$host:$r/"
 rsync -rt -e "$transport" "$old/train_small.npz" "$host:$r/train_old.npz"
 "${ss[@]}" "cd $r && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u values.py train $r"
 rsync -rt -e "$transport" "$host:$r/models" "$host:$r/values_models" "$host:$r/train_small.npz" "$host:$r/fit_lock.json" "$host:$r/values_lock.json" "$work/"
fi
ln -f "$old/val_small.npz" "$work/val_small.npz"
for part in test verify;do
 bash "$repo/sim/dec28_timing_values/collect.sh" "$h" "$host" "$port" "$key" "$part"
done
rsync -rt -e "$transport" "$work/test_small.npz" "$work/verify_small.npz" "$host:$r/"
"${ss[@]}" "cd $r && PYTHONPATH=/dev/shm/dec28_closed_reach:/dev/shm/dec28_straight/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python values.py summary $r --original /dev/shm/dec28_timing_tree --base /dev/shm/dec28_closed_reach"
rsync -rt -e "$transport" "$host:$r/summary.json" "$work/"
