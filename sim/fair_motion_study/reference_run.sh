#!/usr/bin/env bash
set -euo pipefail
root=/workspace/fair_reference
runtime=/opt/aktok_openpi_recovery
cd "$root"
until [[ -s "$runtime/assets_verified" && -e "$runtime/staged" && -e /workspace/mechanism/public.ready ]]; do sleep 4; done
mkdir -p "$root/libero_cfg" /workspace/sim
ln -sfnT /opt/aktok_recovery_sim/LIBERO /workspace/sim/LIBERO
lib=/opt/aktok_recovery_sim/LIBERO/libero/libero
cat > "$root/libero_cfg/config.yaml" <<EOF
benchmark_root: $lib
bddl_files: $lib/bddl_files
init_states: $lib/init_files
assets: $lib/assets
datasets: /opt/aktok_recovery_sim/LIBERO
EOF
export OPENPI_DATA_HOME="$runtime/assets/openpi-cache" XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$runtime/cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$root/libero_cfg"
sock="$root/policy.sock"
if [[ -S "$sock" ]]; then python -c 'import os; os.unlink("/workspace/fair_reference/policy.sock")'; fi
"$runtime/venv/bin/python" -u openpi_worker.py --root "$runtime" --socket "$sock" > model.log 2>&1 &
model=$!
trap 'kill "$model" 2>/dev/null || true' EXIT
until [[ -S "$sock" ]]; do kill -0 "$model"; sleep 2; done
"$runtime/venv/bin/python" -u reference.py
wait "$model"

