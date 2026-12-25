#!/usr/bin/env bash
set -euo pipefail
base=/workspace/aktok/multichunk
study="${1:?registered study path}"
prior_marker="${2:?last phase receipt}"
prior_mutex="${3:?last phase mutex}"
port="${4:?first simulator port}"
official="$base/foundation"
cd "$study"
mkdir -p logs
exec 8>>launch.mutex
flock -n 8 || exit 0
[ ! -s complete ] || exit 0
while [ ! -e "$prior_marker" ]; do sleep 15; done
exec 9>>"$prior_mutex"
flock -x 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=/workspace/aktok/hf HF_HUB_OFFLINE=1 AKTOK_NATIVE_CPU_TORCH=1
export USE_LANG=1 TASK_EMB=0 DEC_LAYERS=2 RUN=tok7_lang_fixed10
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$study/code:$official/code:$base/code:/workspace/encoder:/workspace/sim"
sock="/tmp/aktok_isolated_panel_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$sock" >logs/motor.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [ -S "$sock" ]; do kill -0 "$pid"; sleep 2; done
python -u code/native.py "$study" "$official" "$sock" --port "$port"
wait "$pid"
python - "$study" <<'PY'
import json
from pathlib import Path
import sys
root=Path(sys.argv[1])
registered=json.loads((root/'protocol.json').read_text())
for case in registered['native_panel']:
    base=f"t{case['task']:02d}_i{case['init']:02d}"
    for mode in registered['modes']:
        trace=root/'native'/f'{base}_{mode}.npz'
        if not trace.is_file() or trace.stat().st_size<1024:
            raise ValueError(f'Missing native outcome {trace}')
PY
date -u +'%FT%TZ' >complete.part
mv complete.part complete
