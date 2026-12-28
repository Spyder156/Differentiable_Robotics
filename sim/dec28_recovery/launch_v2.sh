#!/usr/bin/env bash
set -eu
cd /workspace/dec28_recovery
until test -s adapted.complete;do sleep 4;done
export RECOVERY_LOCATOR=adapted_locator.pt RECOVERY_VISION_SOCKET=/tmp/dec28_adapt_vision.sock RECOVERY_TRACK_MEMORY=1 OMP_NUM_THREADS=1
python -u code/serve.py . >logs/serve_v2.log 2>&1 &
pid=$!
until test -S "$RECOVERY_VISION_SOCKET";do kill -0 "$pid";sleep 2;done
python code/relative_motor.py .
for method in relative affine neural direct stale;do bash code/native_pool.sh validation_v2/"$method" "$method" 36,37 'nominal:none,empty:none,nominal:approached_mug_shift,empty:plate_shift' source 7 --force-only;done
python code/qualify.py .
