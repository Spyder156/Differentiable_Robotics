#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/unseen_instructions
source_study=/workspace/aktok/multichunk/foundation_clock
outcome_study=/workspace/aktok/multichunk/foundation_outcomes
motor=/workspace/aktok/multichunk/foundation
cd "$root";mkdir -p logs
exec 8>run.mutex
flock -n 8 || exit 0
while [[ ! -f "$outcome_study/outcomes.json" || ! -f "$root/new_language.npz" ]]; do sleep 20; done
flock -x "$outcome_study/study.mutex" true
mkdir -p heads
cp "$source_study"/heads/{geometry_11.pt,geometry_22.pt,geometry_33.pt,free_11.pt,free_22.pt,free_33.pt,lock.json} heads/
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$motor/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$root/code:$motor/code:$root/../code:/workspace/encoder:/workspace/sim"
socket="/tmp/aktok_novel_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$motor/code/openpi_worker.py" --root "$motor" --socket "$socket" > logs/worker.log 2>&1 &
worker=$!
trap 'kill "$worker" 2>/dev/null || true' EXIT
until [[ -S "$socket" ]]; do kill -0 "$worker"; sleep 2; done
python -u code/native.py "$root" "$motor" "$socket" --port 17680
wait "$worker"
python code/score.py "$root"
