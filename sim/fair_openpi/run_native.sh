#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_openpi
until [[ -e /workspace/mechanism/public.ready && -e /opt/aktok_openpi_recovery/staged && -f normalization.json ]]; do sleep 4; done
mkdir -p /workspace/sim cfg
ln -sfnT /opt/aktok_recovery_sim/LIBERO /workspace/sim/LIBERO
lib=/opt/aktok_recovery_sim/LIBERO/libero/libero
cat >cfg/config.yaml <<EOF
benchmark_root: $lib
bddl_files: $lib/bddl_files
init_states: $lib/init_files
assets: $lib/assets
datasets: /opt/aktok_recovery_sim/LIBERO
EOF
export OPENPI_DATA_HOME=/opt/aktok_openpi_recovery/assets/openpi-cache JAX_COMPILATION_CACHE_DIR=/workspace/fair_openpi/jit
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LIBERO_CONFIG_PATH="$PWD/cfg" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
children=()
for shard in 0 1; do
    /opt/aktok_openpi_recovery/venv/bin/python -u deploy.py "$shard" 2 >"native_$shard.log" 2>&1 &
    children+=("$!")
done
for child in "${children[@]}"; do wait "$child"; done
touch native.complete

