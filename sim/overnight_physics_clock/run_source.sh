#!/usr/bin/env bash
set -euo pipefail
root=/workspace/overnight_clock
foundation=/workspace/aktok/multichunk/foundation
old=/workspace/dec28/clock
cd "$root"
export PYTHONHASHSEED=0 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$root/code:$old/code:/workspace/aktok/multichunk/code:/workspace/encoder:/workspace/sim"
export OPENPI_DATA_HOME="$foundation/assets/openpi-cache" XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=/workspace/overnight_jax
until [[ -s "$foundation/staging.complete" && -f "$root/assets.ready" && -f "$root/python.ready" ]];do sleep 4;done
shard=${1:-0};shards=${2:-1};phase=${3:-all}
sock=/tmp/overnight_physics_${shard}_$BASHPID.sock
parity="$root/official_$shard";mkdir -p "$parity";cp "$root/protocol.json" "$parity/protocol.json"
PYTHONPATH="$old/authors/src" /tmp/aktok_openpi_venv311/bin/python -u "$old/code/traced.py" "$parity" "$foundation/assets/pi05_libero" "$sock" >"$parity/log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [[ -S "$sock" ]];do kill -0 "$pid";sleep 1;done
python -u code/records.py "$root" "$sock" "$root/code/server.py" "$phase" "$shard" "$shards" >"source_$shard.log" 2>&1
wait "$pid"
