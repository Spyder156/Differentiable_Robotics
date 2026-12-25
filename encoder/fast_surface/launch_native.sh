#!/usr/bin/env bash
set -euo pipefail
official=/workspace/aktok/multichunk/foundation
study="$official/fast_camera"
cd "$study"
exec 8>>run.mutex
flock -n 8 || exit 0
test ! -s complete || exit 0
test -s "$official/donor_clock/complete"
exec 9>>"$official/donor_clock/run.mutex"
flock -x 9
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2 RUN=tok7_lang_fixed10
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$study/code:$official/code:$official/../code:/workspace/encoder:/workspace/sim"
mkdir -p logs native
sock="/tmp/aktok_final_camera_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$sock" >logs/worker.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [[ -S "$sock" ]]; do kill -0 "$pid"; sleep 2; done
python -u code/native_innovation.py "$study" "$official" "$sock" --port 17980
wait "$pid"
test "$(find native -type f -name '*.json' | wc -l)" -eq 30
date -u +"%FT%TZ" >complete.part
mv complete.part complete

