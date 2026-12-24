#!/usr/bin/env bash
set -euo pipefail
cd /workspace/aktok/grasp_branch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
while [[ ! -s identity/decisions/none_value_proprio_b50.jsonl || ! -s identity/visual_targets.jsonl ]]; do sleep 3; done
if [[ ! -e identity/seal.json ]]; then python code/seal.py identity identity/seal.json; fi
pids=()
for condition in native visual; do
    args=()
    if [[ "$condition" == visual ]]; then args+=(--visual); fi
    for i in 0 1 2; do
        /workspace/sim/venv/bin/python -u code/identity_generate.py identity --lock identity/seal.json --out "identity/$condition" --shards 3 --shard "$i" "${args[@]}" >"identity/logs/$condition-replay-$i.log" 2>&1 &
        pids+=("$!")
    done
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
