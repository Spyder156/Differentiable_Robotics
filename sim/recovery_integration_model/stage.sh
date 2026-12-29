#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
p="$h/recovery_integration/model"
remote=(bash sim/recovery_integration_model/remote.sh)
w=/tmp/aktok_recovery_integration_model
"${remote[@]}" "mkdir -p $w/{inputs,models,data,correction,code,logs,gate}"
# Original project assets are already resident on this work pod. These links contain no data.
"${remote[@]}" "mkdir -p $w/data/multichunk/cache; ln -sfn /workspace/aktok/encoder_v1c $w/data/encoder_v1c; ln -sfn /dev/shm/multichunk-data/manifest.json $w/data/multichunk/cache/manifest.json; ln -sfn /workspace/aktok/text_clip.npz $w/inputs/text_clip.npz; ln -sfn /workspace/aktok/tasks.json $w/inputs/tasks.json; ln -sfn /tmp/aktok_recovery_integration/bidi_11.pt $w/inputs/bidi_11.pt"
tar -C sim/overnight_attention_actor -cf - actor.py data.py fit.py register.py | "${remote[@]}" "tar --no-same-owner -C $w/code -xf -"
tar -C sim/recovery_integration_model -cf - motor.py gate.py collect_features.py stream_clock.py | "${remote[@]}" "tar --no-same-owner -C $w/code -xf -"
"${remote[@]}" "sha256sum $w/inputs/bidi_11.pt $w/inputs/text_clip.npz $w/data/multichunk/cache/manifest.json" > "$p/stage_digests.txt"
