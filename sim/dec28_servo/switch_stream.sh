#!/usr/bin/env bash
set -euo pipefail
study=/media/raghav/HardDrive1/ActionTokenisation/dec28_servo
r="$study/switches"; shard=$1; mode=$2
mkdir -p "$r/logs"
case "$mode" in
  source) ready="$study/supervised_pose/logs/shard_$shard.complete"; dir=calibration;port=$((21996+shard));;
  test) ready="$r/policy_staged.complete";dir=native;port=$((21998+shard));;
  *) exit 2;;
esac
while ! test -s "$ready";do sleep 20;done
skip=$(python -c 'import pathlib,sys;print(",".join(p.stem for p in pathlib.Path(sys.argv[1]).glob("*.npz")))' "$r/$dir")
run="cd /dev/shm/dec28_servo && export PYTHONPATH=/dev/shm/dec28_servo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl && python -u switches/switch_native.py $mode /dev/shm/dec28_servo/switches --dino /workspace/aktok/hf/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415 --port $port --shard $shard --skip '$skip'"
ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=5 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156 "$run" 2>>"$r/logs/${mode}_$shard.log" | env OPENBLAS_NUM_THREADS=1 python -u "$r/code/switch_native.py" "receive-$mode" "$r" >>"$r/logs/${mode}_$shard.log" 2>&1
python - "$r" "$dir" "$mode" "$shard" <<'PY'
from pathlib import Path
import json,sys
root=Path(sys.argv[1]);spec=json.loads((root/'protocol.json').read_text());key='source' if sys.argv[3]=='source' else 'cases'
for row in spec[key][int(sys.argv[4])::2]:assert (root/sys.argv[2]/(row['key']+'.npz')).is_file(),row['key']
PY
date -u >"$r/logs/${mode}_$shard.complete"
