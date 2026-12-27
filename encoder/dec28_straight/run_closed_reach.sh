#!/usr/bin/env bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
code="$repo/encoder/dec28_straight"
root=/media/raghav/HardDrive1/ActionTokenisation/dec28_straight
out="$root/closed_reach"
remote=/dev/shm/dec28_closed_reach
py=/home/raghav/miniconda3/bin/python
mkdir -p "$out/scenes"
if [[ ! -s "$out/protocol.json" ]]; then
    OPENBLAS_NUM_THREADS=1 "$py" "$code/closed_reach_protocol.py" "$root"
fi
sshcmd=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
"${sshcmd[@]}" "mkdir -p $remote"
for file in closed_reach.py offgrid_stream.py counterfactual_capture.py; do
    "${sshcmd[@]}" "cat > $remote/$file" < "$code/$file"
done
for file in protocol.json bank.npz; do
    "${sshcmd[@]}" "cat > $remote/$file" < "$out/$file"
done
seen=$("$py" -c 'import pathlib,sys;print(",".join(p.stem for p in pathlib.Path(sys.argv[1]).glob("*.npz")))' "$out/scenes")
"${sshcmd[@]}" "cd $remote && env USE_HUB_KERNELS=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONPATH=/dev/shm/dec28_straight/code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u closed_reach.py capture $remote --camera $remote/offgrid_stream.py --skip '$seen'" | "$py" "$code/closed_reach.py" receive "$out/scenes"
OPENBLAS_NUM_THREADS=1 "$py" "$code/closed_reach_report.py" "$root"

