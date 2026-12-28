#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
export AKTOK_WORKER_STUDY=continuity
remote=(bash artifacts/dec28/remote.sh vision)
remote_dir=/workspace/continuity_stop
"${remote[@]}" "mkdir -p $remote_dir"
for f in sim/continuity_wait/fit.py sim/dec29_path_recovery/model.py "$h/dec29_path_recovery/train.npz" "$h/dec29_path_recovery/fresh.npz" "$h/continuity_wait/protocol.json"; do
 "${remote[@]}" "cat > $remote_dir/${f##*/}" <"$f"
done
"${remote[@]}" "cd $remote_dir && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u fit.py fit . && OMP_NUM_THREADS=2 python fit.py decide . fresh.npz"
"${remote[@]}" "tar -C $remote_dir -cf - fit fresh_choices.npz" | tar -C "$h/continuity_wait" -xf -
