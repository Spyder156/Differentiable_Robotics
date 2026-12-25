#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/predictive_token
donor=/workspace/aktok/multichunk/foundation_clock
official=/workspace/aktok/multichunk/foundation
cd "$root"
mkdir -p logs
exec 8>launch.mutex
flock -n 8 || exit 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$root/code:$official/code:$root/../code:/workspace/encoder:/workspace/sim"
python -u code/fit.py "$root" "$donor" seal
while [[ ! -s "$donor/heads/lock.json" ]]; do sleep 10; done
if [[ ! -s heads/lock.json ]]; then python -u code/fit.py "$root" "$donor" fit; fi
while [[ ! -s "$donor/heads/test.json" ]]; do sleep 10; done
if [[ ! -s heads/test.json ]]; then python -u code/fit.py "$root" "$donor" evaluate; fi
while [[ ! -f "$official/reference5/complete" ]]; do sleep 10; done
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
socket="/tmp/aktok_predictive_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$socket" > logs/worker.log 2>&1 &
worker=$!
trap 'kill "$worker" 2>/dev/null || true' EXIT
until [[ -S "$socket" ]]; do kill -0 "$worker"; sleep 2; done
python -u code/deploy.py "$root" "$official" "$socket"
wait "$worker"
python -u code/score.py "$root"
