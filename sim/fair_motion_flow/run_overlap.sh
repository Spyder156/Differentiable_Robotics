#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_overlap
base=/workspace/fair_flow
for item in sim_server.py stress_server.py sim_client.py native_protocol.json runs; do ln -sfnT "$base/$item" "$item"; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$base/cfg" BASE_SIM_SERVER="$base/sim_server.py"
jobs=()
for lane in 0 1; do
    python -u overlap_native.py "$lane" 2 >"lane_$lane.log" 2>&1 &
    jobs+=("$!")
done
for job in "${jobs[@]}"; do wait "$job"; done
find native -type f -name '*.npz' -print0 | sort -z | xargs -0 sha256sum >checksums.tmp
sha256sum noise_receipt.json overlap_protocol.json >>checksums.tmp
mv checksums.tmp checksums.sha256
touch complete

