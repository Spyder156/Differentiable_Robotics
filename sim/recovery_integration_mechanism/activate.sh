#!/usr/bin/env bash
set -euo pipefail
cd /workspace/mechanism
rt=/opt/aktok_recovery_sim
until [[ -f "$rt/LIBERO/libero/libero/benchmark/__init__.py" && -f public.ready ]]; do sleep 2; done
mkdir -p /workspace/sim/cfg
ln -sfnT "$rt/LIBERO" /workspace/sim/LIBERO
ln -sfnT "$rt/venv" /workspace/sim/venv
cp code/config.yaml /workspace/sim/cfg/config.yaml
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg ACQUISITION_ROOT=/workspace/mechanism/inputs
export PYTHONPATH=/workspace/mechanism/inputs/code:/workspace/sim
/workspace/sim/venv/bin/python -c 'import recovery_native; e,o,g=recovery_native.get_env("object",6,17); print(g); e.close()'
touch sim.ready
