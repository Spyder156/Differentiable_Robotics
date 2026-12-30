#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_teacher
until [[ -e source.complete ]]; do sleep 7; done
base=/opt/aktok_openpi_recovery
export OPENPI_DATA_HOME="$base/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR="$base/cache" XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/fair_reference/libero_cfg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -s fit.json ]]; then "$base/venv/bin/python" -u fit.py; fi
"$base/venv/bin/python" -u deploy.py
"$base/venv/bin/python" verify_target.py . /workspace/fair_reference/protocol.json
find source target calibration -type f ! -name '*.part' -print0 | sort -z | xargs -0 sha256sum >teacher_hashes.tmp
sha256sum direct.pt turn.pt fit.json thresholds.json target_audit.json paired.json roster.json learning_protocol.json protocol.json >>teacher_hashes.tmp
mv teacher_hashes.tmp teacher_hashes.sha256
touch finished

