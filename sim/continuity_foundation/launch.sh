#!/usr/bin/env bash
set -euo pipefail
root=/workspace/continuity_foundation
old=/workspace/dec28/clock
foundation=/workspace/aktok/multichunk/foundation
export PYTHONPATH="$root/code:$old/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
cd "$root"
if [[ ! -s fit_lock.json ]]; then python -u code/reader.py "$root" >fit.log 2>&1; fi
if [[ -s utility_protocol.json && ! -s utility_fit.json ]];then python -u code/utility.py train "$root" >utility_fit.log 2>&1;fi
until [[ -s "$foundation/staging.complete" && -f /workspace/dec28/sim_ready && -f /workspace/dec28/vision_ready && -f /workspace/dec28/python_ready ]];do sleep 4;done
export OPENPI_DATA_HOME="$foundation/assets/openpi-cache" XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=/workspace/continuity_jax
sock=/tmp/continuity_pi05_$BASHPID.sock
PYTHONPATH="$old/authors/src" /tmp/aktok_openpi_venv311/bin/python -u "$old/code/traced.py" "$root" "$foundation/assets/pi05_libero" "$sock" >official.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [[ -S "$sock" ]];do kill -0 "$pid";sleep 1;done
python -u code/native.py "$root" "$sock" "$root/code/components_server.py" >native.log 2>&1
wait "$pid"
date -u >native.complete
