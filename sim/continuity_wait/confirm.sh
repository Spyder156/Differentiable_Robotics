#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
out="$h/continuity_wait"
export AKTOK_WORKER_STUDY=continuity
remote=(bash artifacts/dec28/remote.sh clock)
dest=/workspace/continuity_stop
"${remote[@]}" "mkdir -p $dest"
tar -C "$out" -czf - fit | "${remote[@]}" "tar -C $dest --no-same-owner -xzf -"
"${remote[@]}" "cat >$dest/model.py" < sim/dec29_path_recovery/model.py
"${remote[@]}" "cat >$dest/fit.py" < sim/continuity_wait/fit.py
until [[ -s "$out/camera.json" ]];do sleep 5;done
"${remote[@]}" "cat >$dest/confirm.npz" < "$out/confirm.npz"
"${remote[@]}" "cd $dest && OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python fit.py decide . confirm.npz && cat confirm_choices.npz" > "$out/confirm_choices.part"
mv "$out/confirm_choices.part" "$out/confirm_choices.npz"
/home/raghav/miniconda3/bin/python sim/continuity_wait/score.py
