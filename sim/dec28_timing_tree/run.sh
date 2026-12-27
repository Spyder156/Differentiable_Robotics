#!/usr/bin/env bash
set -euo pipefail
h=${1:?supply research HDD root}
host=${2:?supply authorized worker}
port=${3:?supply SSH port}
key=${4:?supply SSH key path}
py=${PYTHON:-python}
work="$h/dec28_timing_tree"
remote=/dev/shm/dec28_timing_tree
repo=$(git rev-parse --show-toplevel)
sshcmd=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=35 -i "$key" -p "$port" "$host")
sshcopy="ssh -o BatchMode=yes -i $key -p $port"
"$py" "$repo/sim/dec28_timing_tree/protocol.py" "$h"
"${sshcmd[@]}" "mkdir -p $remote"
rsync -rt -e "$sshcopy" "$repo/sim/dec28_timing_tree/capture.py" "$repo/sim/dec28_timing_tree/fit.py" "$work/protocol.json" "$host:$remote/"
export PYTHONPATH="$repo/encoder/dec28_straight"
collect(){
 local part=$1
 local seen
 seen=$("$py" -c 'import pathlib,sys;print(",".join(p.stem for p in pathlib.Path(sys.argv[1]).glob("*.npz")))' "$work/$part")
 "${sshcmd[@]}" "cd $remote && env USE_HUB_KERNELS=0 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONPATH=/dev/shm/dec28_closed_reach:/dev/shm/dec28_straight/code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u capture.py $remote $part --skip '$seen'" | "$py" "$repo/encoder/dec28_straight/counterfactual_capture.py" receive "$work/$part"
 "$py" "$repo/sim/dec28_timing_tree/fit.py" compact "$work"
}
if [[ ! -s "$work/fit_lock.json" ]];then
 collect train
 collect val
 rsync -rt -e "$sshcopy" "$work/train_small.npz" "$work/val_small.npz" "$host:$remote/"
 "${sshcmd[@]}" "cd $remote && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python fit.py fit $remote"
 rsync -rt -e "$sshcopy" "$host:$remote/models" "$host:$remote/fit_lock.json" "$work/"
fi
collect test
collect verify
"$py" "$repo/sim/dec28_timing_tree/fit.py" summary "$work"

"$py" "$repo/paper/dec28_tree_view.py" "$work"
