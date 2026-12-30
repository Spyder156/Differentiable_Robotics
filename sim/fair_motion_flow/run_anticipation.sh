#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_anticipation
base=/workspace/fair_flow
for link in data episodes.json public_tasks.jsonl sim_server.py stress_server.py sim_client.py native_protocol.json; do
    ln -sfnT "$base/$link" "$link"
done
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$base/cfg" BASE_SIM_SERVER="$base/sim_server.py"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Keep the original study's memory allocation and simulator queue independent.
until [[ -e "$base/fit.complete" ]]; do sleep 9; done
python -u train_anticipation.py > training.log 2>&1 &
training=$!
until [[ -e "$base/native.complete" ]]; do
    if ! kill -0 "$training" 2>/dev/null && [[ ! -e fit.complete ]]; then wait "$training"; exit 1; fi
    sleep 9
done
run_panel() {
    local seed="$1" scope="$2"
    local jobs=()
    for lane in 0 1 2 3; do
        python -u -c 'import sys; from pathlib import Path; import native; from anticipation import AnticipatingExpert; native.ROOT=Path("/workspace/fair_anticipation"); native.run(int(sys.argv[1]),4,9600,int(sys.argv[2]),sys.argv[3],AnticipatingExpert,28940)' "$lane" "$seed" "$scope" >> "lane_$lane.log" 2>&1 &
        jobs+=("$!")
    done
    for job in "${jobs[@]}"; do wait "$job"; done
}
run_panel 11 full
run_panel 22 balanced
run_panel 33 balanced
run_panel 22 full
run_panel 33 full
wait "$training"
touch native.complete

