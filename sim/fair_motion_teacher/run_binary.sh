#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_binary
base=/opt/aktok_openpi_recovery
export PYTHONPATH=/workspace/fair_teacher OPENPI_DATA_HOME="$base/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR="$base/cache" XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/fair_reference/libero_cfg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
until [[ -f /workspace/fair_overlap_ref/complete ]]; do sleep 7; done
"$base/venv/bin/python" -u mask_binary.py >fit.log 2>&1
"$base/venv/bin/python" -u deploy_binary.py >native.log 2>&1
find true masked zero -type f \( -name '*.npz' -o -name '*.pt' -o -name '*.json' \) -print0 | sort -z | xargs -0 sha256sum >checksums.tmp
sha256sum paired.json fits.json binary_ablation.json >>checksums.tmp
mv checksums.tmp checksums.sha256
touch complete

