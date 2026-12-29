#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
r="$h/overnight_physics";new="$r/encoder_ablation/token_recall"
w=/workspace/encoder_ablation/token_recall
remote=(bash artifacts/dec28/remote.sh vision)
python sim/overnight_token_recall/stage_donors.py "$r"
"${remote[@]}" "mkdir -p $w/{code,models,parents,donors,logs,native,source_probe}; ln -sfn /workspace/encoder_ablation/inputs $w/inputs"
tar -C "$r/actor" -cf - models/bidi_{11,22,33}.pt | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
tar -C "$r/actor/locks" -cf - bidi_{11,22,33}.json | "${remote[@]}" "cd $w/parents && tar --no-same-owner -xf -"
tar -C "$r/actor/code" -cf - actor.py native.py data.py fit.py measure.py register.py vector.py prefixes.py revision.py | "${remote[@]}" "cd $w/code && tar --no-same-owner -xf -"
tar -C "$new" -cf - donors | "${remote[@]}" "cd $w && tar --no-same-owner -xf -"
tar -C "$r/actor/revision/native" -cf - spatial_t03_i06_bidi_{revised,prefix_only}_11.npz | "${remote[@]}" "cd $w/source_probe && tar --no-same-owner -xf -"
cat "$r/actor/inputs/source_pixels.npz" | "${remote[@]}" "cat >$w/source_probe/source_pixels.npz"
weights="$h/full_chunks_dec25/worker/runtime/aktok/encoder_v1c/encoder_v1c_step6000.pt"
cat "$weights" | "${remote[@]}" "cat >$w/original_camera.pt"
"${remote[@]}" "cd $w && test -s original_camera.pt && date -u >stage.ready"
