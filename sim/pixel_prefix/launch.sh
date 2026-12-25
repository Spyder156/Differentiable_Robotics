#!/usr/bin/env bash
set -euo pipefail
base=/workspace/aktok/multichunk
study="$base/pixel_prefix"
official="$base/foundation"
cd "$study"
mkdir -p logs
exec 8>>run.mutex
flock -n 8 || exit 0
[ ! -s complete ] || exit 0
while [[ ! -s selection.json || ! -s root_release.json ]]; do sleep 10; done
export PYTHONPATH="$study/code:$base/pixel_native/code:$official/code:$base/code:/workspace/encoder:/workspace/sim"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1
export USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2 RUN=tok7_lang_fixed10
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
sock="/tmp/aktok_pixel_prefix_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$sock" >logs/motor.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [ -S "$sock" ]; do kill -0 "$pid"; sleep 2; done
python -u code/run.py "$study" "$base/pixel_native" "$official" "$sock"
wait "$pid"
date -u +'%FT%TZ' >complete.part
mv complete.part complete
