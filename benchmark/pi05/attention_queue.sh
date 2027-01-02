#!/usr/bin/env bash
set -euo pipefail
cd /workspace/libero_backend_v1
export FULL_PI_ROOT="$PWD" PYTHONPATH="$PWD/code/bench:$PWD/code/actor:$PWD/code:$PWD/release/src:$PWD/release/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec 7>>activity/attention_followup.lock
flock -n 7 || exit 0
# The native team serializes the 9 primary evaluations. Once the last evaluation
# has returned at least one physical path, its entire 80-start process owns the
# GPU mutex until the last primary result is written. The supplemental learner
# can safely wait for that single lease, behind all primary training and physics.
until [[ -s outputs/geometry_return/step002048/receipt.json ]] &&
      compgen -G 'native/trials/geometry_return/step002048/*.npz' >/dev/null;do
    [[ ! -e stop_new_work ]] || exit 75
    sleep 15
done
bash code/job.sh fit flock -x activity/gpu.lock venv/bin/python -u code/bench/attention_followup.py --root "$PWD" --port 33220 --check-capacity
