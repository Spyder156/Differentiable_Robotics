#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_openpi
base=/opt/aktok_openpi_recovery
export OPENPI_DATA_HOME="$base/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR="$PWD/jit" XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LIBERO_CONFIG_PATH="$PWD/cfg" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
shard=$1
pid=${2:-0}
if (( pid > 0 )); then
    while [[ ! -f shard"$shard".complete && -f /proc/"$pid"/cmdline ]] &&
          tr '\0' ' ' </proc/"$pid"/cmdline | grep -Fq -- "-u deploy.py $shard 2"; do
        sleep 10
    done
fi
for attempt in 1 2 3; do
    if [[ -f shard"$shard".complete ]]; then break; fi
    "$base/venv/bin/python" -u deploy.py "$shard" 2 >>"resume_$shard.log" 2>&1 || true
done
test -e shard"$shard".complete
if [[ -f shard0.complete && -f shard1.complete ]]; then touch native.complete; fi

