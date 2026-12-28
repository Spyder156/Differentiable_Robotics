#!/usr/bin/env bash
set -euo pipefail
root=/workspace/long_geometry
export PYTHONPATH="$root/code:$root/joint:$root/actor:/workspace/overnight_actor/inputs"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export BASE_SIM_SERVER=/workspace/overnight_actor/inputs/sim_server.py INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$root"
case "${1:?stage}" in
 register) python -c 'from pathlib import Path;from long_design import register;register(Path.cwd())';;
 fit) python -u code/long_fit.py "$root";;
 native) python -u code/long_native.py "$root";;
 score) python -u code/long_score.py "$root";;
esac
