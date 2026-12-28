#!/usr/bin/env bash
set -euo pipefail
c=$(cd "$(dirname "$0")" && pwd)
out=/media/raghav/HardDrive1/ActionTokenisation/dec29_path_recovery
r=/dev/shm/dec29_path_recovery
py=/home/raghav/miniconda3/bin/python
while [[ $(ls "$out"/outcomes/*.npz | wc -l) -lt 192 ]]; do sleep 10; done
node=(ssh -o BatchMode=yes -o ConnectTimeout=15 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
"${node[@]}" "cat > $r/witness.py" < "$c/witness.py"
"${node[@]}" "cd $r && env PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /workspace/sim/venv/bin/python witness.py protocol.json" | "$py" "$c/collect.py" receive "$out"

