#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/foundation_clock
official=/workspace/aktok/multichunk/foundation
cd "$root"
mkdir -p logs
exec 8>launch.mutex
flock -n 8 || exit 0
while [[ ! -f "$official/native/wave2/complete" || ! -f "$root/protocol.json" ]]; do sleep 20; done
# The previous program releases this lock after its final JAX worker exits.
flock -x "$official/run.lock" true
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$root/code:$official/code:$root/../code:/workspace/encoder:/workspace/sim"
sock="/tmp/aktok_foundation_clock_$$.sock"
pid=
cleanup(){ if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi; }
trap cleanup EXIT TERM
with_motor(){
    local phase="$1"; shift
    sock="/tmp/aktok_foundation_clock_${phase}_$$.sock"
    env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$sock" > "logs/worker-$phase.log" 2>&1 &
    pid=$!
    until [[ -S "$sock" ]]; do kill -0 "$pid"; sleep 2; done
    "$@" "$sock"
    wait "$pid"
    pid=
}
if [[ ! -e heads/lock.json ]]; then
    with_motor source python -u code/teacher.py "$root" source
    python -u code/fit.py "$root" fit
fi
if [[ ! -e heads/test.json ]]; then
    with_motor test python -u code/teacher.py "$root" test
    python -u code/prefix_audit.py "$root"
fi
with_motor native python -u code/native.py "$root" "$official"
python -u code/score.py "$root"
