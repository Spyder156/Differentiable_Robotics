#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/foundation
study="$root/donor_clock"
device="${1:?candidate identifier}"; prior_marker="${2:?previous study marker}"; prior_mutex="${3:?previous study mutex}"
cd "$study"
exec 8>>run.mutex
flock -n 8 || exit 0
if [ -s complete ]; then exit 0; fi
test -e "$prior_marker"
exec 9>>"$prior_mutex"
flock -x 9
if [ "$device" != c ]; then test -s "$root/cross_device_ready.json"; fi
export OPENPI_DATA_HOME="$root/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export AKTOK_NATIVE_CPU_TORCH=1 USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2 RUN=tok7_lang_fixed10
export PYTHONPATH="$root/code:$root/../code:/workspace/encoder:/workspace/sim"
sock="/tmp/aktok_donorclock_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$root/code/openpi_worker.py" --root "$root" --socket "$sock" >worker.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [ -S "$sock" ]; do kill -0 "$pid"; sleep 2; done
python -u donor_clock.py run --root "$root" --device "$device" --socket "$sock"
wait "$pid"
test "$(find native -type f -name '*.json' | wc -l)" -eq 32
date -u +"%FT%TZ" >complete.part
mv complete.part complete
