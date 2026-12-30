#!/usr/bin/env bash
set -euo pipefail
cd /workspace/fair_correction
base=/workspace/fair_flow
anticipation=/workspace/fair_anticipation
official=/opt/aktok_openpi_recovery
for link in sim_client.py sim_server.py stress_server.py native_protocol.json; do ln -sfnT "$base/$link" "$link"; done
for variant in demo visited; do
    mkdir -p "$variant"
    for link in sim_server.py stress_server.py native_protocol.json; do ln -sfnT "$base/$link" "$variant/$link"; done
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$base/cfg" BASE_SIM_SERVER="$base/sim_server.py"
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR="$official/cache" XLA_PYTHON_CLIENT_PREALLOCATE=false
until [[ -s "$official/assets_verified" && -e "$official/staged" && -e "$anticipation/fit.complete" && -e "$anticipation/latency.json" && -e "$anticipation/command_probe.json" ]]; do sleep 10; done
if ! [[ -e source.complete ]]; then
    if [[ -S policy.sock ]]; then unlink policy.sock; fi
    "$official/venv/bin/python" -u openpi_worker.py --root "$official" --socket "$PWD/policy.sock" >expert.log 2>&1 &
    expert=$!
    trap 'kill "$expert" 2>/dev/null || true' EXIT
    until [[ -S policy.sock ]]; do kill -0 "$expert"; sleep 2; done
    python -u handoff.py >source.log 2>&1
    wait "$expert"
    trap - EXIT
fi
python -u handoff_verify.py . >verification.log 2>&1
python -u correct.py >training.log 2>&1
# Dataset APIs and frozen weights stay on their original public worker.
for variant in demo visited; do
    jobs=()
    for lane in 0 1 2; do
        python -u -c 'from pathlib import Path; import sys,native; native.ROOT=Path("/workspace/fair_correction")/sys.argv[1]; native.run(int(sys.argv[2]),3,13200,11,"full",port_base=29200)' "$variant" "$lane" >> "native_$lane.log" 2>&1 &
        jobs+=("$!")
    done
    for job in "${jobs[@]}"; do wait "$job"; done
done
find source demo/runs demo/native visited/runs visited/native -type f \( -name '*.npz' -o -name '*.pt' -o -name '*.json' \) -print0 | sort -z | xargs -0 sha256sum >checksums.tmp
sha256sum handoff_audit.json correction_protocol.json >>checksums.tmp
mv checksums.tmp checksums.sha256
touch complete

