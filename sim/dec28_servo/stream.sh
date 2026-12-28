#!/usr/bin/env bash
set -euo pipefail
r=/media/raghav/HardDrive1/ActionTokenisation/dec28_servo
shard=${1:-0};count=${2:-1};port=$((21980+shard));mkdir -p "$r/logs" "$r/native"
skip=$(python -c 'import pathlib,sys;print(",".join(p.stem for p in sorted((pathlib.Path(sys.argv[1])/"native").glob("*.npz"))))' "$r")
run="cd /dev/shm/dec28_servo && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl && python -u native.py run . --dino /workspace/aktok/hf/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415 --port $port --shard $shard --shards $count --skip '$skip'"
ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=5 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156 "$run" 2>>"$r/logs/shard_$shard.log" | env OPENBLAS_NUM_THREADS=1 python -u "$r/code/native.py" receive "$r" >>"$r/logs/shard_$shard.log" 2>&1
date -u >"$r/logs/shard_$shard.complete"
