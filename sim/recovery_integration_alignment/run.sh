#!/usr/bin/env bash
set -euo pipefail
cd /workspace/mechanism/alignment
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl ACQUISITION_ROOT=$PWD/inputs LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=$PWD/code:$PWD/inputs/code:/workspace/sim
phase=$1
mkdir -p logs "$phase"
pids=()
for i in {0..7}; do
    /workspace/sim/venv/bin/python -u code/alignment_native.py "$PWD" "$phase" "$i" 8 > "logs/${phase}_$i.log" 2>&1 &
    pids+=("$!")
done
status=0;for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ $status == 0 ]]; then touch "$phase.complete"; fi
exit "$status"
