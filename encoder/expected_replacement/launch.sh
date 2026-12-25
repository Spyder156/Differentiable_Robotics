#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/foundation/expected_replacement
official=/workspace/aktok/multichunk/foundation
prior=/workspace/aktok/multichunk/static_cadence
cd "$root"
exec 8>>run.mutex
flock -n 8 || exit 0
test ! -s complete || exit 0
until test -s "$prior/shard-1.complete"; do sleep 5; done
exec 9>>"$prior/shard-1.mutex"
flock -x 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENPI_DATA_HOME="$official/assets/openpi-cache" JAX_COMPILATION_CACHE_DIR=/tmp/aktok_jax_compiled XLA_PYTHON_CLIENT_PREALLOCATE=false
sock="/tmp/aktok_expected_replacement_$$.sock"
env -u PYTHONPATH /tmp/aktok_openpi_venv311/bin/python -u "$official/code/openpi_worker.py" --root "$official" --socket "$sock" >worker.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until [[ -S "$sock" ]]; do kill -0 "$pid"; sleep 2; done
python -u code/sample.py "$root" "$sock"
wait "$pid"
date -u +"%FT%TZ" >complete.part
mv complete.part complete

