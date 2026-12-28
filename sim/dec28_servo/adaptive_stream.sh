#!/usr/bin/env bash
set -euo pipefail
p=/media/raghav/HardDrive1/ActionTokenisation/dec28_servo
r=$p/adaptive
shard=${1:?};port=$((21988+shard))
while ! test -s "$p/penalty/logs/shard_$shard.complete";do sleep 30;done
mkdir -p "$r/native" "$r/logs"
skip=$(python -c 'import pathlib,sys;print(",".join(p.stem for p in sorted((pathlib.Path(sys.argv[1])/"native").glob("*.npz"))))' "$r")
run="cd /dev/shm/dec28_servo && export PYTHONPATH=/dev/shm/dec28_servo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl && python -u adaptive/adaptive_native.py run /dev/shm/dec28_servo/adaptive --dino /workspace/aktok/hf/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415 --port $port --shard $shard --shards 2 --skip '$skip'"
ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=5 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156 "$run" 2>>"$r/logs/shard_$shard.log" | env OPENBLAS_NUM_THREADS=1 python -u "$r/code/adaptive_native.py" receive "$r" >>"$r/logs/shard_$shard.log" 2>&1
date -u >"$r/logs/shard_$shard.complete"
