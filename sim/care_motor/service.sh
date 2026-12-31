#!/usr/bin/env bash
set -euo pipefail
cd /workspace/care_motor
until [[ -e parents.ready && -e /workspace/fair_openpi/data.ready && -e /opt/aktok_openpi_recovery/staged ]];do sleep 4;done
export PYTHONPATH="$PWD:/workspace/fair_openpi" OPENPI_DATA_HOME=/opt/aktok_openpi_recovery/assets/openpi-cache
export JAX_COMPILATION_CACHE_DIR=/workspace/care_motor/jit XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $1 == train ]];then exec /opt/aktok_openpi_recovery/venv/bin/python -u fit.py;fi
until [[ -e /workspace/mechanism/public.ready && -e delta.json ]];do sleep 4;done
export LIBERO_CONFIG_PATH=/workspace/fair_openpi/cfg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
mkdir -p /workspace/sim "$LIBERO_CONFIG_PATH"
ln -sfnT /opt/aktok_recovery_sim/LIBERO /workspace/sim/LIBERO
lib=/opt/aktok_recovery_sim/LIBERO/libero/libero
cat >"$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $lib
bddl_files: $lib/bddl_files
init_states: $lib/init_files
assets: $lib/assets
datasets: /opt/aktok_recovery_sim/LIBERO
EOF
exec /opt/aktok_openpi_recovery/venv/bin/python -u native.py
