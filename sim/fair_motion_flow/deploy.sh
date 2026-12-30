#!/usr/bin/env bash
set -euo pipefail
root=/workspace/fair_flow
cd "$root"
until [[ -e /workspace/mechanism/public.ready ]]; do sleep 5; done
mkdir -p "$root/cfg" /workspace/sim
ln -sfnT /opt/aktok_recovery_sim/LIBERO /workspace/sim/LIBERO
lib=/opt/aktok_recovery_sim/LIBERO/libero/libero
cat > "$root/cfg/config.yaml" <<EOF
benchmark_root: $lib
bddl_files: $lib/bddl_files
init_states: $lib/init_files
assets: $lib/assets
datasets: /opt/aktok_recovery_sim/LIBERO
EOF
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$root/cfg"
lanes=4
run_panel() {
    local until="$1" seed="$2" scope="$3"
    local children=()
    for ((i=0; i<lanes; i++)); do
        python -u native.py "$i" "$lanes" "$until" "$seed" "$scope" >> "$root/native_$i.log" 2>&1 &
        children+=("$!")
    done
    for child in "${children[@]}"; do wait "$child"; done
}
run_panel 600 11 balanced
run_panel 2400 11 nominal
run_panel 9600 11 full
run_panel 9600 22 full
run_panel 9600 33 full
touch "$root/native.complete"

