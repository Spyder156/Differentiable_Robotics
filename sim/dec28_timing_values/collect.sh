#!/bin/bash
set -euo pipefail
h=${1:?HDD root}
host=${2:?worker host}
port=${3:?SSH port}
key=${4:?SSH key}
phase=${5:?train, test or verify}
py=${PYTHON:-python}
repo=$(git rev-parse --show-toplevel);work="$h/dec28_timing_values";r=/dev/shm/dec28_timing_values
ss=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -i "$key" -p "$port" "$host")
transport="ssh -o BatchMode=yes -i $key -p $port"
"${ss[@]}" "mkdir -p $r"
rsync -rt -e "$transport" "$repo/sim/dec28_timing_tree/capture.py" "$repo/sim/dec28_timing_tree/fit.py" "$work/protocol.json" "$host:$r/"
seen=$("$py" -c 'import sys,pathlib;print(",".join(p.stem for p in pathlib.Path(sys.argv[1]).glob("*.npz")))' "$work/$phase")
"${ss[@]}" "cd $r && env USE_HUB_KERNELS=0 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONPATH=/dev/shm/dec28_closed_reach:/dev/shm/dec28_straight/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u capture.py $r $phase --values --skip '$seen'" | "$py" "$repo/encoder/dec28_straight/counterfactual_capture.py" receive "$work/$phase"
"$py" "$repo/sim/dec28_timing_tree/fit.py" compact "$work"
