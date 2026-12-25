#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/foundation
cd "$root/parity"
exec 8>>run.mutex
flock -n 8 || exit 0
if [ -s "$root/cross_device_ready.json" ]; then exit 0; fi
while [ ! -s "$root/staging.complete" ]; do sleep 5; done
bash "$root/parity/pin_runtime.sh" >pin.log 2>&1
while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 17500 ]; do sleep 10; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OPENPI_DATA_HOME="$root/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2 RUN=tok7_lang_fixed10
export AKTOK_NATIVE_CPU_TORCH=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export PYTHONPATH="$root/code:$root/../code:/workspace/encoder:/workspace/sim"
sock="/tmp/aktok_cross5090_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$root/code/openpi_worker.py" --root "$root" --socket "$sock" >worker.log 2>&1 &
worker=$!
trap 'kill "$worker" 2>/dev/null || true' EXIT
until [ -S "$sock" ]; do kill -0 "$worker"; sleep 2; done
python -u cross_device.py --root "$root" --socket "$sock"
wait "$worker"
python -c 'import json; assert json.load(open("comparison.json"))["exact"]'
cp comparison.json "$root/cross_device_ready.part"
mv "$root/cross_device_ready.part" "$root/cross_device_ready.json"
