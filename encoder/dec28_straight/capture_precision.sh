#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation
run="$root/dec28_straight/precision_physical"
mkdir -p "$run/scenes"
code=$(cd "$(dirname "$0")" && pwd)
py=/home/raghav/miniconda3/bin/python
if [[ ! -s "$run/protocol.json" ]]; then
    "$py" "$code/precision_capture.py" plan "$root/dec27_repr" > "$run/protocol.pending"
    mv "$run/protocol.pending" "$run/protocol.json"
fi
key="$HOME/.runpod/ssh/runpodctl-ssh-key"
node=(ssh -o BatchMode=yes -i "$key" -p 28201 root@213.173.110.156)
remote=/dev/shm/dec28_straight
"${node[@]}" "cat > $remote/code/precision_capture.py" < "$code/precision_capture.py"
"${node[@]}" "cat > $remote/precision_physical.json" < "$run/protocol.json"
seen=$("$py" -c 'from pathlib import Path;import sys;print(",".join(p.stem for p in Path(sys.argv[1]).glob("*.npz")))' "$run/scenes")
"${node[@]}" "cd $remote; env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONPATH=$remote/code python -u code/precision_capture.py produce /dev/shm/dec27_repr --plan precision_physical.json --server $remote/code/sim_server.py --port 17994 --log $remote/precision_sim.log --skip '$seen'" | "$py" "$code/precision_capture.py" receive "$run/scenes"
"$py" -c 'from pathlib import Path;import sys,json,hashlib;r=Path(sys.argv[1]);a={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((r/"scenes").glob("*.npz"))};assert len(a)==40;(r/"native_capture.json").write_text(json.dumps(a,indent=2))' "$run"

