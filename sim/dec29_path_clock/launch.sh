#!/usr/bin/env bash
set -euo pipefail
study=/workspace/dec29_clock
old=/workspace/dec28/clock
foundation=/workspace/aktok/multichunk/foundation
export PYTHONPATH="$study/code:$old/code:$old/encoder/code:$foundation/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENPI_DATA_HOME="$foundation/assets/openpi-cache"
export JAX_COMPILATION_CACHE_DIR=/workspace/dec29_jax
cd "$study"
until [[ -s "$foundation/staging.complete" && -e /workspace/dec28/sim_ready && -e /workspace/dec28/vision_ready && -e /workspace/dec28/python_ready ]]; do sleep 4; done
python code/capture.py register "$old" "$study"
serve() {
    local phase=$1
    socket="/tmp/aktok29_${phase}_${BASHPID}.sock"
    PYTHONPATH="$old/authors/src" /tmp/aktok_openpi_venv311/bin/python -u "$old/code/traced.py" "$study" "$foundation/assets/pi05_libero" "$socket" >"$phase.official.log" 2>&1 &
    server_pid=$!
    until [[ -S "$socket" ]]; do kill -0 "$server_pid"; sleep 1; done
}
trap 'if [[ -n ${server_pid:-} ]]; then kill "$server_pid" 2>/dev/null || true; fi' EXIT
if [[ ! -s source.complete ]]; then
    serve source
    python -u "$old/code/forks.py" "$study" "$socket" "$old/code/server.py" train >source.log 2>&1
    wait "$server_pid"; unset server_pid
    date -u >source.complete
fi
if [[ ! -s inputs.npz ]]; then python -u code/capture.py pack "$old" "$study" >pack.log 2>&1; fi
if [[ ! -s fit_lock.json ]]; then python -u code/path_model.py "$study" >train.log 2>&1; fi
serve execution
python -u code/native.py "$study" "$socket" "$old/code/server.py" >execution.log 2>&1
wait "$server_pid"; unset server_pid
python -u code/summarize.py "$study"
date -u >study.complete
