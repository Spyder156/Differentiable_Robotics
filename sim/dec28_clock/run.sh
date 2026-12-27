#!/usr/bin/env bash
set -euo pipefail
root=/workspace/dec28/clock
foundation=/workspace/aktok/multichunk/foundation
cd "$root"
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENPI_DATA_HOME="$foundation/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok-dec28-jax
until [[ -s "$foundation/staging.complete" && -e /workspace/dec28/sim_ready && -e /workspace/dec28/python_ready ]]; do sleep 5; done
phase=${1:-natural}
sock="/tmp/aktok28_${phase}_${BASHPID}.sock"
PYTHONPATH="$root/authors/src" /tmp/aktok_openpi_venv311/bin/python -u "$root/code/traced.py" "$root" "$foundation/assets/pi05_libero" "$sock" >"$root/${phase}_official.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [[ -S "$sock" ]]; do kill -0 "$pid"; sleep 1; done
export PYTHONPATH="$root/code:$foundation/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
if [[ $phase == natural ]]; then
 python -u "$root/code/natural.py" "$root" "$sock" "$foundation/code/sim_server.py"
elif [[ $phase == fusion_live ]]; then
 python -u "$root/code/live_fusion.py" "$root" "$sock" "$root/code/server.py"
elif [[ $phase == broad ]]; then
 python -u "$root/code/broad.py" "$root" "$sock" "$foundation/code/sim_server.py"
elif [[ $phase == live ]]; then
 python -u "$root/code/live.py" "$root" "$sock" "$root/code/server.py"
elif [[ $phase == redraw ]]; then
 python -u "$root/code/redraw.py" "$root" "$sock"
else
 python -u "$root/code/forks.py" "$root" "$sock" "$root/code/server.py" "$phase"
fi
wait "$pid"
date -u >"$phase.complete"
