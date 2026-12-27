#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
r=/media/raghav/HardDrive1/ActionTokenisation/dec28_straight
out="$r/confirm_reach"
remote=/dev/shm/dec28_confirm_reach
py=/home/raghav/miniconda3/bin/python
mkdir -p "$out/scenes"
"$py" "$code/confirm_reach_protocol.py" "$r"
node=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
"${node[@]}" "mkdir -p $remote"
for file in confirm_reach_native.py closed_reach.py offgrid_stream.py counterfactual_capture.py; do
    "${node[@]}" "cat > $remote/$file" < "$code/$file"
done
"${node[@]}" "cat > $remote/protocol.json" < "$out/protocol.json"
"${node[@]}" "cat > $remote/bank.npz" < "$r/closed_reach/bank.npz"
seen=$("$py" -c 'import pathlib,sys;print(",".join(p.stem for p in pathlib.Path(sys.argv[1]).glob("*.npz")))' "$out/scenes")
"${node[@]}" "cd $remote && env USE_HUB_KERNELS=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONPATH=/dev/shm/dec28_straight/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u confirm_reach_native.py capture $remote --skip '$seen'" | "$py" "$code/confirm_reach_native.py" receive "$out/scenes"
OPENBLAS_NUM_THREADS=1 "$py" "$code/confirm_reach_report.py" "$r"

