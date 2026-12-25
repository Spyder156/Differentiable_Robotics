#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/foundation_outcomes
official=/workspace/aktok/multichunk/foundation
teacher=/workspace/aktok/multichunk/foundation_clock
cd "$root"; mkdir -p logs
exec 8>study.mutex
flock -n 8 || exit 0
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$root/code:$official/code:$root/../code:/workspace/encoder:/workspace/sim"
python code/pairs.py "$root" "$official" seal
while [[ ! -e "$teacher/outcomes.json" ]]; do sleep 20; done
flock -x "$teacher/launch.mutex" true
pid=
cleanup(){ if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi; }
trap cleanup EXIT TERM
with_motor(){
    local phase="$1"; shift
    local sock="/tmp/aktok_outcome_${phase}_$$.sock"
    env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$sock" > "logs/worker-$phase.log" 2>&1 &
    pid=$!
    until [[ -S "$sock" ]]; do kill -0 "$pid"; sleep 2; done
    "$@" "$sock"
    wait "$pid"; pid=
}
if [[ ! -e heads/lock.json ]]; then
    with_motor source python -u code/pairs.py "$root" "$official" source
    python -u code/branch_fit.py "$root" fit
fi
if [[ ! -e heads/paired.json ]]; then
    with_motor test python -u code/pairs.py "$root" "$official" test
    python -u code/branch_fit.py "$root" evaluate
fi
with_motor native python -u code/deploy.py "$root" "$official"
python -u code/score.py "$root"
