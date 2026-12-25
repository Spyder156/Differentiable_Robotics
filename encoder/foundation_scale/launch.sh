#!/usr/bin/env bash
set -euo pipefail
base=/workspace/aktok/multichunk
root="$base/foundation_scale";official="$base/foundation"
cd "$root";mkdir -p logs
exec 8>launch.mutex
flock -n 8 || exit 0
while [[ ! -s "$official/cross_device_ready.json" || ! -s "$root/transfer.complete" ]]; do sleep 10; done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$root/code:$official/code:$base/code:/workspace/encoder:/workspace/sim"
worker=
trap 'if [[ -n "$worker" ]]; then kill "$worker" 2>/dev/null || true; fi' EXIT
with_motor(){
    local phase="$1";shift
    local socket="/tmp/aktok_scale_${phase}_$$.sock"
    env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$socket" > "logs/motor-$phase.log" 2>&1 &
    worker=$!
    until [[ -S "$socket" ]]; do kill -0 "$worker";sleep 2;done
    "$@" "$socket"
    wait "$worker";worker=
}
if [[ ! -s heads/lock.json ]]; then
    with_motor source python -u code/teacher.py "$root" source
    python -u code/train.py "$root" fit
fi
if [[ ! -s heads/test.json ]]; then
    with_motor test python -u code/teacher.py "$root" test
    python -u code/train.py "$root" evaluate
fi
while [[ ! -e "$base/native/worker_d/visualmetric_pca192_free_s11_two20.complete" ]]; do sleep 15; done
for panel in small_long large_long small_new large_new; do
    cap=1;if [[ $panel == large* ]]; then cap=8;fi
    sub="$root/$panel"
    [[ ! -e "$sub/complete" ]] || continue
    mkdir -p "$sub/heads" "$sub/logs"
    cp "$root/heads/exposure_$cap/"{geometry_11.pt,geometry_22.pt,geometry_33.pt,free_11.pt,free_22.pt,free_33.pt,lock.json} "$sub/heads/"
    with_motor "$panel" python -u code/native.py "$sub" "$official" --port 17850
    python code/score.py "$sub"
    date -u > "$sub/complete"
done
date -u > complete
