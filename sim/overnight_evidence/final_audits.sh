#!/usr/bin/env bash
set -euo pipefail
cd /workspace/evidence
export ACQUISITION_ROOT=$PWD MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace/sim
until [[ -f data.complete ]]; do sleep 15; done
for i in 0 1; do /workspace/sim/venv/bin/python -u code/audit_physics.py --shard "$i" --shards 2 >>logs/initial_audit_$i.log 2>&1 & done
wait
num=$(find initial_audit -name '*.json' | wc -l)
[[ "$num" -eq 39 ]]
touch initial_audit.complete
until [[ -f recovery/live_test.complete ]]; do sleep 15; done
python -u code/score_recovery.py >>logs/recovery_score.log 2>&1
