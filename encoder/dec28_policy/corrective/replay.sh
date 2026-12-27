#!/bin/bash
set -euo pipefail
R=/media/raghav/HardDrive1/ActionTokenisation/dec28_policy/corrective
RSH="ssh -o BatchMode=yes -o ConnectTimeout=12 -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p 28201"
HOST=root@213.173.110.156
mkdir -p "$R/diagnostics"
until test "$(wc -l < "$R/.acknowledged")" -eq 320; do sleep 30; done
# The native acquisition process has already published its final sealed row.
$RSH "$HOST" 'cd /dev/shm/dec28_corrective; export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/code"; nohup flock -n replay.run python -u replay.py >logs/replay.log 2>&1 </dev/null &'
while :; do
  rsync -rtq -e "$RSH" "$HOST:/dev/shm/dec28_corrective/diagnostics/" "$R/diagnostics/"
  if test "$(find "$R/diagnostics" -name '*.json' | wc -l)" -eq 18; then break; fi
  sleep 20
done
