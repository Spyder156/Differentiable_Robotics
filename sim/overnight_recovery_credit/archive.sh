#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics OPENBLAS_NUM_THREADS=1
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
r="$h/encoder_ablation/recovery_credit"
w=/workspace/encoder_ablation/recovery_credit
remote=(bash artifacts/dec28/remote.sh vision)
until [[ -s "$r/fit.complete" ]];do sleep 20;done
"${remote[@]}" "cd $w && sha256sum fits/* code/*.py sensors.npz protocol.json inputs.json rows.json calibration.json camera_receipt.json fit.complete" >"$r/producer.sha256"
for _ in {1..20};do
 if (cd "$r" && sha256sum --quiet -c producer.sha256);then break;fi
 sleep 10
done
(cd "$r" && sha256sum --quiet -c producer.sha256)
python sim/overnight_recovery_credit/score.py "$r"

