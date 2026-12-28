#!/usr/bin/env bash
set -euo pipefail
r=/media/raghav/HardDrive1/ActionTokenisation/dec28_servo
shard=${1:?};count=2;port=$((21984+shard))
while ! test -s "$r/logs/shard_$shard.complete"; do sleep 30; done
mkdir -p "$r/penalty/native" "$r/penalty/logs"
cp "$r/launch.json" "$r/penalty/launch.json"
skip=$(python -c 'import pathlib,sys;print(",".join(p.stem for p in sorted((pathlib.Path(sys.argv[1])/"native").glob("*.npz"))))' "$r/penalty")
run="cd /dev/shm/dec28_servo && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl && python -u penalty_control.py run . --dino /workspace/aktok/hf/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415 --port $port --shard $shard --shards $count --skip '$skip'"
ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=5 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156 "$run" 2>>"$r/penalty/logs/shard_$shard.log" | env OPENBLAS_NUM_THREADS=1 python -u "$r/code/penalty_control.py" receive "$r/penalty" >>"$r/penalty/logs/shard_$shard.log" 2>&1
date -u >"$r/penalty/logs/shard_$shard.complete"
