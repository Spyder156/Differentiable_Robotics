#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=/media/raghav/HardDrive1/ActionTokenisation/continuity_wait
ssh_node=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
remote=/workspace/continuity_wait_capture
"${ssh_node[@]}" "mkdir -p $remote; cat > $remote/protocol.json" <"$out/protocol.json"
"${ssh_node[@]}" "cat > $remote/collect.py" <"$here/../dec29_path_recovery/collect.py"
skip=$(/home/raghav/miniconda3/bin/python -c 'import sys,pathlib; print(",".join(x.stem for x in pathlib.Path(sys.argv[1]).glob("*.npz")))' "$out/outcomes")
"${ssh_node[@]}" "cd $remote && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/sim/venv/bin/python collect.py collect protocol.json --skip '$skip'" | /home/raghav/miniconda3/bin/python "$here/../dec29_path_recovery/collect.py" receive "$out"
