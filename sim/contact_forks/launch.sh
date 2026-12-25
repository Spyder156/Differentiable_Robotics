#!/usr/bin/env bash
set -euo pipefail
base=/workspace/aktok/multichunk
root="$base/contact_forks";official="$base/foundation"
cd "$root";mkdir -p logs
exec 8>launch.mutex
flock -n 8 || exit 0
while [[ ! -s "$official/cross_device_ready.json" || ! -e "$root/python_ready" ]]; do sleep 8; done
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$root/code:$official/code:$base/code:/workspace/encoder:/workspace/sim"
pid=
trap 'if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi' EXIT
with_motor(){
    local phase="$1";shift
    local socket="/tmp/aktok_contact_${phase}_$$.sock"
    env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$socket" >"logs/motor-$phase.log" 2>&1 &
    pid=$!
    until [[ -S "$socket" ]]; do kill -0 "$pid";sleep 2;done
    "$@" "$socket"
    wait "$pid";pid=
}
python -u code/collect.py "$root" "$official" seal
if [[ ! -e heads/lock.json ]]; then
    with_motor source python -u code/collect.py "$root" "$official" source
    python -u code/branch_fit.py "$root" fit
fi
if [[ ! -s heads/paired.json ]]; then
    with_motor test python -u code/collect.py "$root" "$official" test
    python -u code/branch_fit.py "$root" evaluate
fi
if [[ -e uniform.complete ]]; then python -u code/compare.py "$root" "$base/uniform_contact_control"; fi
with_motor native python -u code/deploy.py "$root" "$official"
python code/score.py "$root"
date -u > complete
