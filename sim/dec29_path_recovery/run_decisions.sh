#!/usr/bin/env bash
set -euo pipefail
c=$(cd "$(dirname "$0")" && pwd)
out=/media/raghav/HardDrive1/ActionTokenisation/dec29_path_recovery
r=/dev/shm/dec29_path_recovery
py=/home/raghav/miniconda3/bin/python
while [[ ! -s "$out/fit_lock.json" || ! -s "$out/fresh_feature_lock.json" ]]; do
    for unit in dec29-path-fit dec29-path-camera dec29-path-native; do
        if systemctl --user is-failed --quiet "$unit"; then echo "$unit needs attention" >&2;exit 1;fi
    done
    sleep 16
done
node=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=25 -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p 28201 root@213.173.110.156)
for file in decide.py diagnostics.py; do "${node[@]}" "cat > $r/$file" < "$c/$file"; done
tar -C "$out" -cf - historical_2d fresh.npz | "${node[@]}" "cd $r && tar xf -"
"${node[@]}" "cd $r && env TMPDIR=$r/tmp CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -u decide.py $r"
"${node[@]}" "cd $r && tar cf - choices.jsonl choice_lock.json trace.json forecast_quality.json dimensionality.json" | tar -C "$out" -xf -
# Test returns are read only after the complete independent choice lock has arrived.
while [[ $(ls "$out"/outcomes/*.npz | wc -l) -lt 192 ]]; do sleep 5; done
OPENBLAS_NUM_THREADS=1 "$py" "$c/report.py" "$out"

