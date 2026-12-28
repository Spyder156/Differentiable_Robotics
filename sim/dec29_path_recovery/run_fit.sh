#!/usr/bin/env bash
set -euo pipefail
c=$(cd "$(dirname "$0")" && pwd)
out=/media/raghav/HardDrive1/ActionTokenisation/dec29_path_recovery
r=/dev/shm/dec29_path_recovery
node=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=25 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
while [[ ! -s "$out/known_features.json" ]]; do sleep 5; done
for file in model.py train.py fund.py protocol.py; do "${node[@]}" "cat > $r/$file" < "$c/$file"; done
for file in train.npz calibration.npz historical.npz; do "${node[@]}" "cat > $r/$file" < "$out/$file"; done
"${node[@]}" "cd $r && mkdir -p tmp && env TMPDIR=$r/tmp CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 FIT_THREADS=3 PYTHONDONTWRITEBYTECODE=1 python -u train.py $r" | tee "$out/fit.log"
"${node[@]}" "cd $r && tar cf - models fit_lock.json" | tar -xf - -C "$out"

