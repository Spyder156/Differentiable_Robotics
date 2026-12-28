#!/bin/bash
set -euo pipefail
H=/media/raghav/HardDrive1/ActionTokenisation
R="$H/dec29_path_actor"
A=root@213.173.110.156
SSH="ssh -o BatchMode=yes -i /home/raghav/.runpod/ssh/runpodctl-ssh-key -p 28201"
P=/workspace/aktok/dec29_path_actor
mkdir -p "$R"/{code,inputs,models,test,receipts,logs}
cp -p encoder/dec29_path_actor/*.py encoder/dec29_path_actor/PROTOCOL.md "$R/code"
cp -p encoder/dec28_policy/policy.py encoder/dec28_straight/{straight_model.py,straight_runtime.py} sim/{sim_client.py,sim_server.py} "$R/code"
for name in predictive_11 predictive_22 predictive_33; do cp -p "$H/dec28_policy/models/$name.pt" "$R/inputs/"; done
cp -p "$H/dec28_policy/encoders/predictive.pt" "$H/dec28_policy/data/"{text_clip.npz,projections.npz,design.json} "$R/inputs/"
/home/raghav/miniconda3/bin/python encoder/dec29_path_actor/register.py "$R"
$SSH "$A" "mkdir -p $P/{code,inputs,models,logs,outbox,rows}"
rsync -rtq -e "$SSH" "$R/code/" "$A:$P/code/"
rsync -rtq -e "$SSH" "$R/inputs/" "$A:$P/inputs/"
rsync -rtq -e "$SSH" "$R/protocol.json" "$A:$P/"
