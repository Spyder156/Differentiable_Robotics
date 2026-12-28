#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
root=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/physical_time
for role in policy recovery;do
 (bash artifacts/dec28/remote.sh "$role" 'sha256sum /workspace/joint_staging_assets.tar.gz /workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt /workspace/aktok/multichunk/cache/manifest.json /workspace/overnight_joint/code/{joint.py,fit_joint.py,native_joint.py} /workspace/overnight_joint/actor/{actor.py,native.py,data.py} /workspace/overnight_joint/inputs/text_clip.npz' >"$root/fork_$role.sha256") &
 ids+=($!)
done
for id in "${ids[@]}";do wait "$id";done
cmp "$root/fork_policy.sha256" "$root/fork_recovery.sha256"
bash artifacts/dec28/remote.sh recovery 'cat >/workspace/physical_time/fork_verified.sha256' <"$root/fork_recovery.sha256"
