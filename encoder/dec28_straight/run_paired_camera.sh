#!/usr/bin/env bash
set -euo pipefail
root=${1:?study HDD folder}
host=${2:?existing worker host}
port=${3:?SSH port}
key=${4:?SSH key}
py=${PYTHON:-python}
code=$(cd "$(dirname "$0")" && pwd)
remote=/dev/shm/dec28_paired_camera
out="$root/paired_camera"
options=()
if [[ ${5:-balanced} == cross ]];then
 options=(--cross)
 remote=/dev/shm/dec28_paired_cross
 out="$out/cross"
fi
"$py" "$code/paired_camera_reach.py" register "$root" "${options[@]}"
if [[ ${5:-balanced} == cross ]];then
 until [[ -s "$root/paired_camera/summary.json" && -s "$root/paired_camera/index.html" ]];do sleep 15;done
fi
ssh_node=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -i "$key" -p "$port" "$host")
"${ssh_node[@]}" "mkdir -p $remote"
rsync -rt -e "ssh -o BatchMode=yes -i $key -p $port" "$code/paired_camera_reach.py" "$code/closed_reach.py" "$code/offgrid_stream.py" "$code/counterfactual_capture.py" "$code/straight_model.py" "$root/closed_reach/bank.npz" "$out/protocol.json" "$root"/guarded/models/small_{prediction,straight}_{11,22,33}.pt "$host:$remote/"
seen=$("$py" -c 'from pathlib import Path; import sys; print(",".join(p.stem for p in Path(sys.argv[1]).glob("*.npz")))' "$out/scenes")
"${ssh_node[@]}" "cd $remote && env USE_HUB_KERNELS=0 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONPATH=/dev/shm/dec28_straight/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u paired_camera_reach.py capture $remote ${options[*]} --skip '$seen'" | "$py" "$code/paired_camera_reach.py" receive "$out/scenes"
if [[ ${5:-balanced} == cross ]];then
 OPENBLAS_NUM_THREADS=1 "$py" "$code/paired_camera_cross_results.py" "$root"
else
 OPENBLAS_NUM_THREADS=1 "$py" "$code/paired_camera_results.py" "$root"
fi
