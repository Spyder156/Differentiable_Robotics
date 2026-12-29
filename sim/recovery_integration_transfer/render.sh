#!/usr/bin/env bash
set -euo pipefail
base=/workspace/mechanism
export RECOVERY_INTEGRATION="$base/foundation" ACQUISITION_ROOT="$base/inputs"
export PYTHONPATH="$base/pi_code:$base/inputs/code:/workspace/sim" LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
mkdir -p "$base/transfer/logs"
pids=()
for split in test source; do
    for lane in 0 1; do
        /workspace/sim/venv/bin/python -u "$base/transfer/render.py" "$base" "$split" "$lane" 2 >"$base/transfer/logs/${split}_$lane.log" 2>&1 &
        pids+=("$!")
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
touch "$base/transfer/render.complete"
