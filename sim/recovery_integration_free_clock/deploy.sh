#!/usr/bin/env bash
set -euo pipefail
archive=${1:?HDD study directory}
host=${2:?host}
port=${3:?port}
remote=/tmp/aktok_recovery_integration
key="$HOME/.runpod/ssh/runpodctl-ssh-key"
opts=(-o BatchMode=yes -o ServerAliveInterval=25 -i "$key")
gate="$archive/phase_grid/fit/gates.pt"
expected=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["weights_sha256"])' "$archive/phase_grid/fit/weights_lock.json")
actual=$(sha256sum "$gate" | cut -d' ' -f1)
test "$expected" = "$actual"
scp "${opts[@]}" -P "$port" "$gate" "$host:$remote/phase_grid_gates.pt"
scp "${opts[@]}" -P "$port" sim/recovery_integration_free_clock/live.py "$host:$remote/study/grid_live.py"
until test -f "$archive/phase_grid/native.complete"; do sleep 4; done
python3 sim/recovery_integration_native/relay.py "$archive" ssh "${opts[@]}" -p "$port" "$host" "cd $remote && env RECOVERY_INTEGRATION=$remote INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$remote/gates python -u study/grid_live.py"
touch "$archive/phase_grid/live.complete"
