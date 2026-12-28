#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation/substep
export AKTOK_WORKER_STUDY=overnight_physics
until [[ -s "$root/precision/scores.json" ]];do sleep 25;done
bash artifacts/dec28/remote.sh vision 'cd /workspace/encoder_ablation/substep && sha256sum precision.py precision/{protocol.json,scores.json,*.npz}' >"$root/precision/producer.sha256"
until (cd "$root" && sha256sum --quiet -c precision/producer.sha256);do sleep 25;done
(( $(wc -l <"$root/precision/producer.sha256") == 35 ))
cp "$root/precision/producer.sha256" "$root/precision/verified.sha256"
