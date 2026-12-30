#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_openpi
base=/opt/aktok_openpi_recovery
export OPENPI_DATA_HOME="$base/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR="$PWD/jit" XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LIBERO_CONFIG_PATH="$PWD/cfg" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
run="$base/venv/bin/python"
if [[ "${1:-}" == train ]]; then
    exec "$run" -u extended.py
fi
if [[ "${1:-}" != spare ]]; then
    until [[ -f native.complete ]]; do sleep 10; done
fi
children=()
for shard in 0 1; do
    nice -n 10 "$run" -u deploy.py "$shard" 2 1 >>"extended_native_$shard.log" 2>&1 &
    children+=("$!")
done
for child in "${children[@]}"; do wait "$child"; done
touch extended_native.complete

