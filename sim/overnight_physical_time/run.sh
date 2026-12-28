#!/usr/bin/env bash
set -euo pipefail
root=/workspace/physical_time
cd "$root"
export PYTHONPATH="$root/code:$root/legacy/code:$root/actor:$root/inputs"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt BASE_SIM_SERVER="$root/inputs/sim_server.py" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
until [[ -f data.ready && -f packages.ready && -s code/native_time.py ]];do sleep 5;done
case "$1" in
 train) python -u code/fit_time.py "$root" ;;
 native) until [[ -s protocol.json && -f parity.ready ]];do sleep 5;done;python -u code/native_time.py "$root" 8 "${2:-0}" 2 ;;
 parity) python -u -c 'from native import parity;from pathlib import Path;parity(Path("/workspace/physical_time"))';touch parity.ready ;;
 audit) python -u code/audit_time.py ;;
esac
