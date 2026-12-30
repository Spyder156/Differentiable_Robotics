#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_calendar
base=/opt/aktok_openpi_recovery
export PYTHONPATH=/workspace/fair_teacher OPENPI_DATA_HOME="$base/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR="$base/cache" XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/fair_reference/libero_cfg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$base/venv/bin/python" -u clock_transfer.py lock
until [[ -f /workspace/fair_slip/complete ]]; do sleep 15; done
"$base/venv/bin/python" -u clock_transfer.py execute >native.log 2>&1
"$base/venv/bin/python" -u clock_transfer.py audit >audit.log 2>&1
find target -name '*.npz' -print0 | sort -z | xargs -0 sha256sum >checksums.tmp
sha256sum registration.json calendar_confirmation.json audit.json >>checksums.tmp
mv checksums.tmp checksums.sha256
touch complete

