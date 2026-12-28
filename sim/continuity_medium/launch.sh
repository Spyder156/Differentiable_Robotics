#!/usr/bin/env bash
set -euo pipefail
root=/workspace/continuity_medium
trained=/workspace/continuity_foundation
old=/workspace/dec28/clock
foundation=/workspace/aktok/multichunk/foundation
export PYTHONHASHSEED=0 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$root:$trained/code:$old/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
export OPENPI_DATA_HOME="$foundation/assets/openpi-cache" XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=/workspace/continuity_jax
cd "$root"
if [[ ! -s oriented_fit.json ]];then python -u oriented.py "$root" "$trained" >oriented.log 2>&1;fi
if [[ -s direction_protocol.json && ! -s direction_fit.json ]];then python direction_control.py "$root" "$trained";fi
until [[ -s "$trained/native.complete" ]];do sleep 10;done
sock=/tmp/continuity_medium_$BASHPID.sock
PYTHONPATH="$old/authors/src" /tmp/aktok_openpi_venv311/bin/python -u "$old/code/traced.py" "$root" "$foundation/assets/pi05_libero" "$sock" > official.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [[ -S "$sock" ]];do kill -0 "$pid";sleep 1;done
python -u study.py run "$root" "$trained" "$sock" >native.log 2>&1
wait "$pid"
date -u >native.complete
