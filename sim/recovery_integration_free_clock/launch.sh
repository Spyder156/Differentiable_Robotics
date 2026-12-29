#!/usr/bin/env bash
set -euo pipefail
archive=${1:?HDD study directory}
host=${2:?host}
port=${3:?port}
remote=/tmp/aktok_recovery_integration
key="$HOME/.runpod/ssh/runpodctl-ssh-key"
args=(-o BatchMode=yes -o ServerAliveInterval=25 -i "$key")
ssh_args=(ssh "${args[@]}" -p "$port" "$host")
scp "${args[@]}" -P "$port" "$archive/phase_grid/protocol.json" "$host:$remote/phase_grid.json"
scp "${args[@]}" -P "$port" sim/recovery_integration_free_clock/rollout.py "$host:$remote/study/phase_grid.py"
for split in source test; do
    python3 sim/recovery_integration_native/relay.py "$archive" "${ssh_args[@]}" "cd $remote && env RECOVERY_INTEGRATION=$remote INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$remote/gates python -u study/phase_grid.py $split --width 2"
done
touch "$archive/phase_grid/native.complete"
