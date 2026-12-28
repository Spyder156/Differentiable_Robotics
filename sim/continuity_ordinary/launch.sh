#!/usr/bin/env bash
set -euo pipefail
root=/workspace/continuity_medium
field="$root/ordinary"
trained=/workspace/continuity_foundation
old=/workspace/dec28/clock
foundation=/workspace/aktok/multichunk/foundation
cd "$root"; touch "$field/parallel.active"
pid=""
trap 'code=$?; if [[ -n "$pid" ]];then kill "$pid" 2>/dev/null || true;fi; if [[ $code != 0 ]];then echo "$code" >"$field/parallel.failed";fi' EXIT
export PYTHONHASHSEED=0 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$root:$trained/code:$old/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
export OPENPI_DATA_HOME="$foundation/assets/openpi-cache" XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=/workspace/continuity_jax
sock=/tmp/continuity_ordinary_$BASHPID.sock
mkdir -p "$field/motor"
cp "$root/protocol.json" "$field/motor/protocol.json"
PYTHONPATH="$old/authors/src" /tmp/aktok_openpi_venv311/bin/python -u "$old/code/traced.py" "$field/motor" "$foundation/assets/pi05_libero" "$sock" > "$field/official.log" 2>&1 &
pid=$!
until [[ -S "$sock" ]];do kill -0 "$pid";sleep 1;done
python -u standalone.py "$root" "$sock" > "$field/execution.log" 2>&1
wait "$pid";pid=""
date -u > "$field/parallel.complete"
