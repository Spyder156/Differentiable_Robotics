#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_anticipation_controls
base=/workspace/fair_flow
for module in model.py train.py source.py; do
    cp /workspace/fair_anticipation/"$module" "$module"
done
export PYTHONPATH="$PWD:$base" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$base/cfg" BASE_SIM_SERVER="$base/sim_server.py"
for treatment in no_sensor_loss no_action_input; do
    mkdir -p "$treatment"
    for link in sim_server.py native_protocol.json; do ln -sfnT "$base/$link" "$treatment/$link"; done
done
if [[ "${1:-}" == train ]]; then exec python -u control_anticipation.py train; fi
until [[ -e /workspace/fair_anticipation/native.complete ]]; do sleep 15; done
children=()
for lane in 0 1 2 3; do
    python -u control_anticipation.py "$lane" >>"lane_$lane.log" 2>&1 &
    children+=("$!")
done
for child in "${children[@]}"; do wait "$child"; done
find no_sensor_loss no_action_input -type f \( -name '*.npz' -o -name '*.pt' -o -name 'step*.json' \) -print0 | sort -z | xargs -0 sha256sum >checksums.tmp
sha256sum anticipation_controls.json >>checksums.tmp
mv checksums.tmp checksums.sha256
touch complete

