#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/dec27_credit
official=/workspace/aktok/multichunk/foundation
cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2 RUN=tok7_lang_fixed10
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok-dec27-jax XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$root/code:$official/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
sock="/tmp/aktok_dec27_pi_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$sock" >logs/official.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [[ -S "$sock" ]]; do kill -0 "$pid"; sleep 1; done
python -u code/online.py "$root" "$official" "$sock"
wait "$pid"
date -u >complete
