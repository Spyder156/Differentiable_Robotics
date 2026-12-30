#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_slip
base=/opt/aktok_openpi_recovery
export PYTHONPATH=/workspace/fair_teacher OPENPI_DATA_HOME="$base/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR="$base/cache" XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/fair_reference/libero_cfg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python register.py
until [[ -s smoke.json && -s /workspace/fair_binary/fits.json ]]; do sleep 15; done
if [[ "${1:-}" != spare ]]; then
    until [[ -f /workspace/fair_binary/complete ]]; do sleep 15; done
fi
exec 9>native.lock
flock 9
if [[ -f complete ]]; then exit 0; fi
"$base/venv/bin/python" -u run.py native >native.log 2>&1
"$base/venv/bin/python" -u verify.py . >audit.log 2>&1
find target -name '*.npz' -print0 | sort -z | xargs -0 sha256sum >checksums.tmp
sha256sum protocol.json registration.json smoke.json verified.json >>checksums.tmp
mv checksums.tmp checksums.sha256
touch complete

