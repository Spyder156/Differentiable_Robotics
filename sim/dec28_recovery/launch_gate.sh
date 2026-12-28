#!/usr/bin/env bash
set -euo pipefail
cd /workspace/dec28_recovery
until test -s gate_actor.json; do sleep 5; done
method=$(python -c 'import json;print(json.load(open("gate_actor.json"))["chosen"])')
export RECOVERY_TRACK_MEMORY=1 RECOVERY_VISION_SOCKET=/tmp/dec28_adapt_vision.sock
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HOME=/workspace/aktok/hf
if ! test -s labels.complete; then
bash code/native_pool.sh labels/train "$method" 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 'nominal:none,mild:none,large:none' source 7
bash code/native_pool.sh labels/validation "$method" 32,33,34,35 'nominal:none,mild:none,large:none' source 7
date -u > labels.complete
fi
python -u code/gate.py . >logs/gate_fit.log 2>&1
test -s gates/gate_lock.json
python -u code/gate_service.py . >logs/gate_service.log 2>&1 &
gatepid=$!
trap 'kill "$gatepid" 2>/dev/null || true' EXIT
until test -S /tmp/dec28_recovery_gate.sock; do kill -0 "$gatepid"; sleep 3; done
/workspace/sim/venv/bin/python code/new_states.py .
bash code/native_pool.sh labels/test "$method" 0,1,2,3,4,5,6,7,8,9 'nominal:none,orthogonal:none,diagonal:none,nominal:approached_mug_shift,empty:plate_shift' test_states 7 --online
python -u code/score_gate.py . >logs/score_gate.log 2>&1
python code/contrasts.py .
python code/placement_view.py .
date -u >complete
