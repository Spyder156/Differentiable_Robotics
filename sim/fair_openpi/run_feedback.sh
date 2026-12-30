#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_motion_feedback
export PYTHONPATH="$PWD:/workspace/fair_openpi" OPENPI_DATA_HOME=/opt/aktok_openpi_recovery/assets/openpi-cache
export JAX_COMPILATION_CACHE_DIR=/workspace/fair_openpi/jit XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH=/workspace/fair_openpi/cfg
children=()
for lane in 0 1 2; do
    /opt/aktok_openpi_recovery/venv/bin/python -u deploy_feedback.py "$lane" 3 >>"lane_$lane.log" 2>&1 &
    children+=("$!")
done
for child in "${children[@]}"; do wait "$child"; done
find native runs -type f \( -name '*.msgpack' -o -name '*.npz' -o -name 'step43200.json' \) -print0 | sort -z | xargs -0 sha256sum >checksums.tmp
sha256sum measured_feedback.json motion_normalization.json >>checksums.tmp
mv checksums.tmp checksums.sha256
touch complete
