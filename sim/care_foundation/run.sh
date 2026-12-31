#!/usr/bin/env bash
set -euo pipefail
root=/workspace/care_foundation
runtime=/opt/aktok_openpi_recovery
cd "$root"
until [[ -s "$runtime/assets_verified" && -e "$runtime/staged" && -e /workspace/mechanism/public.ready ]]; do sleep 4; done
mkdir -p "$root/libero_cfg" /workspace/sim
ln -sfnT /opt/aktok_recovery_sim/LIBERO /workspace/sim/LIBERO
lib=/opt/aktok_recovery_sim/LIBERO/libero/libero
cat > "$root/libero_cfg/config.yaml" <<CONFIG
benchmark_root: $lib
bddl_files: $lib/bddl_files
init_states: $lib/init_files
assets: $lib/assets
datasets: /opt/aktok_recovery_sim/LIBERO
CONFIG
export OPENPI_DATA_HOME="$runtime/assets/openpi-cache" XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$runtime/cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$root/libero_cfg"
if [[ "${1:-}" == replay || "${1:-}" == repair || "${1:-}" == calendar || "${1:-}" == clauses || "${1:-}" == deadline ]]; then
    job=$1
    if [[ "$job" == calendar ]]; then job=plan_calendar; fi
    shift
    exec "$runtime/venv/bin/python" -u "$job.py" "$@"
fi
if [[ "${1:-}" == study || "${1:-}" == ablation || "${1:-}" == confirmation || "${1:-}" == noise || "${1:-}" == stock_reference || "${1:-}" == allocation_confirmation || "${1:-}" == allocation ]]; then
    exec "$runtime/venv/bin/python" -u "$1.py"
fi
exec "$runtime/venv/bin/python" -u rollout.py "$@"
