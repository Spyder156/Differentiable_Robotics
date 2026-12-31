#!/usr/bin/env bash
# This worker serializes the 3B model with native miniature jobs.
set -euo pipefail
cd /workspace/care_motor
until [[ -f all.complete && -f fit.complete ]];do sleep 12;done
export PYTHONPATH="$PWD:/workspace/fair_openpi" OPENPI_DATA_HOME=/opt/aktok_openpi_recovery/assets/openpi-cache
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LIBERO_CONFIG_PATH=/workspace/fair_openpi/cfg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
py=/opt/aktok_openpi_recovery/venv/bin/python
mkdir -p foundation
motor(){
  rm -f foundation/motor.sock
  "$py" -u openpi_worker.py --root /opt/aktok_openpi_recovery --socket "$PWD/foundation/motor.sock" >>foundation/official.log 2>&1 &
  motor_pid=$!
  until [[ -S foundation/motor.sock ]];do kill -0 "$motor_pid";sleep 2;done
}
if [[ ! -e foundation/source.complete ]]; then
 motor
 "$py" -u foundation_data.py
 wait "$motor_pid"
fi
if [[ ! -e foundation/fit.complete ]]; then "$py" -u foundation_fit.py;fi
if [[ ! -e foundation/native.complete ]];then
 motor
 "$py" -u foundation_native.py
 wait "$motor_pid"
fi
