#!/usr/bin/env bash
# Resume a single immutable roster at its first absent, atomically written case.
set -euo pipefail
cd /workspace/dec29_path_demo
role=$1
old_pid=${2:-0}
case "$role" in
    native0|native1)
        lane=${role#native}
        cmd=(python -u code/native.py . --lane "$lane")
        marker="native_lane${lane}.complete"
        ;;
    conditioned|coverage)
        parent=fixed
        if [[ "$role" == coverage ]];then parent=coverage;fi
        cmd=(python -u code/native_conditioned.py . --parent "$parent")
        marker="${role}_lane0.complete"
        ;;
    *) exit 2;;
esac
exec 9>"$role.guard.lock"
flock -n 9 || exit 0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HOME=/workspace/aktok/hf MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
if [[ "$old_pid" != 0 ]];then
    while kill -0 "$old_pid" 2>/dev/null;do sleep 8;done
fi
for attempt in {1..15}; do
    if [[ -s "$marker" ]];then break;fi
    "${cmd[@]}" >"${role}_retry${attempt}.log" 2>&1 || true
    if [[ -s "$marker" ]];then break;fi
    if ! grep -Eq 'closed its connection|Connection reset|BrokenPipe|input/output error|sim server did not start|timed out|CUDA out of memory' "${role}_retry${attempt}.log";then exit 1;fi
    sleep 10
done
test -s "$marker"
if [[ "$role" == conditioned || "$role" == coverage ]];then python code/native_conditioned.py . --parent "$parent" --summary;fi
