#!/usr/bin/env bash
set -euo pipefail
r=/media/raghav/HardDrive1/ActionTokenisation/dec28_servo
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
while ! { test -s "$r/logs/shard_0.complete" && test -s "$r/logs/shard_1.complete"; }; do sleep 45;done
python "$r/code/geometry.py" bundle "$r"
ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=5 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156 'cd /dev/shm/dec28_servo && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 python geometry_pipe.py . /workspace/aktok/hf/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415' < "$r/geometry/pixels.npz" > "$r/geometry/encoding.part"
mv "$r/geometry/encoding.part" "$r/geometry/encoding.npz"
python "$r/code/geometry.py" analyze "$r" --upstream "$r/code"
date -u > "$r/geometry/complete"
