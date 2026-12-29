#!/usr/bin/env bash
set -euo pipefail
cd /workspace/mechanism
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ACQUISITION_ROOT=/workspace/mechanism/inputs LIBERO_CONFIG_PATH=/workspace/sim/cfg PYTHONPATH=/workspace/mechanism/inputs/code:/workspace/sim
until [[ -e sim.ready && -e libs.ready ]]; do sleep 2; done
n=${1:-8}
pids=()
for ((i=0; i<n; i++)); do
    /workspace/sim/venv/bin/python -u code/native.py "$PWD" "$i" "$n" > "logs/native_$i.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ $status == 0 ]]; then touch finished; fi
exit "$status"
