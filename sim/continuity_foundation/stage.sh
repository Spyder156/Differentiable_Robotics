#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=continuity
h=/media/raghav/HardDrive1/ActionTokenisation
r=(bash artifacts/dec28/remote.sh clock)
root=/workspace/continuity_foundation
"${r[@]}" "mkdir -p $root/code /workspace/dec28/clock"
tar -C sim/continuity_foundation -cf - launch.sh reader.py native.py components_server.py utility.py | "${r[@]}" "tar -C $root/code --no-same-owner -xf -"
tar -C sim/dec29_path_clock -cf - path_model.py camera.py | "${r[@]}" "tar -C $root/code --no-same-owner -xf -"
tar -C probe -cf - grasp_state.py dinov2_base_config.json | "${r[@]}" "tar -C $root/code --no-same-owner -xf -"
tar -C sim -cf - sim_client.py | "${r[@]}" "tar -C $root/code --no-same-owner -xf -"
tar -C "$h/dec28_clock" --exclude=__pycache__ --exclude=.git -cf - authors/src code | "${r[@]}" 'tar -C /workspace/dec28/clock --no-same-owner -xf -'
tar -C "$h/continuity_foundation" -cf - inputs.npz live_protocol.json direct_sensitivity.json protocol.json utility_labels.npy utility_protocol.json | "${r[@]}" "tar -C $root --no-same-owner -xf -"
"${r[@]}" "cd $root && nohup bash code/launch.sh > launch.log 2>&1 </dev/null &"
