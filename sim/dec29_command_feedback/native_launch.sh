#!/usr/bin/env bash
set -euo pipefail
cd /workspace/dec29_command_feedback
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
until [[ -s offline.json ]];do sleep 4;done
lane(){
    local id=$1
    for attempt in {1..12}; do
        if [[ -s "lane$id.complete" ]];then return;fi
        python -u code/deploy.py . --lane "$id" >"native_${id}_${attempt}.log" 2>&1 || true
        if [[ -s "lane$id.complete" ]];then return;fi
        if ! grep -Eq 'closed its connection|Connection reset|BrokenPipe|sim server did not start|timed out' "native_${id}_${attempt}.log";then return 1;fi
        sleep 5
    done
    return 1
}
lane 0 & p0=$!
lane 1 & p1=$!
wait "$p0";wait "$p1"
python code/deploy.py . --summary
date -u >study.complete
