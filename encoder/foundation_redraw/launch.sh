#!/usr/bin/env bash
set -euo pipefail
study=/workspace/aktok/multichunk/foundation/redraw_audit
official=/workspace/aktok/multichunk/foundation
cd "$study"
exec 8>>run.mutex
flock -n 8 || exit 0
test ! -s complete || exit 0
marker="${1:?prior completion marker}"
mutex="${2:?released predecessor mutex}"
test -s "$marker"
exec 9>>"$mutex"
flock -x 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
sock="/tmp/aktok_redraw_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$sock" >worker.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [[ -S "$sock" ]]; do kill -0 "$pid"; sleep 2; done
python -u code/collect.py "$study" "$sock"
wait "$pid"
OPENBLAS_NUM_THREADS=2 python -u code/analyze.py "$study"
date -u +"%FT%TZ" >complete.part
mv complete.part complete

