#!/usr/bin/env bash
set -euo pipefail
cd /workspace/dec28_recovery
until test -s locator.complete && test -s direct.complete; do sleep 5; done
env OMP_NUM_THREADS=1 python -u code/serve.py . >logs/serve.log 2>&1 &
visionpid=$!
until test -S /tmp/dec28_recovery_vision.sock; do kill -0 "$visionpid"; sleep 2; done
for method in affine neural direct stale; do
  bash code/native_pool.sh "validation/$method" "$method" 30,31 'nominal:none,empty:none,nominal:approached_mug_shift,empty:plate_shift' source 6 --force-only
done
python code/validate.py .
