#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
h=/media/raghav/HardDrive1/ActionTokenisation
out="$h/dec29_path_recovery"
r=/dev/shm/dec29_path_recovery
py=/home/raghav/miniconda3/bin/python
mkdir -p "$out"/{observations,outcomes}
"$py" "$d/protocol.py" "$h"
node=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=25 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
"${node[@]}" "mkdir -p $r"
"${node[@]}" "cat > $r/collect.py" < "$d/collect.py"
"${node[@]}" "cat > $r/protocol.json" < "$out/protocol.json"
done_ids=$("$py" -c 'import pathlib,sys;print(",".join(p.stem for p in pathlib.Path(sys.argv[1]).glob("*.npz")))' "$out/outcomes")
"${node[@]}" "cd $r && env PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /workspace/sim/venv/bin/python collect.py collect protocol.json --skip '$done_ids'" | "$py" "$d/collect.py" receive "$out"

