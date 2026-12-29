#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation
r="$base/fixed_cutter"
w=/workspace/encoder_ablation/fixed_cutter
until [[ -s "$r/prediction_lock.json" ]];do sleep 20;done
bash artifacts/dec28/remote.sh vision "cd $w && sha256sum fits/* code/fit_fixed.py protocol.json sensors.npz target_audit.json camera_receipt.json prediction_lock.json" >"$r/producer.sha256"
for _ in {1..20};do
 if (cd "$r" && sha256sum --quiet -c producer.sha256);then break;fi
 sleep 10
done
(cd "$r" && sha256sum --quiet -c producer.sha256)
python sim/overnight_fixed_cutter/score_fixed.py "$base" original
until [[ -s "$base/recovery_replication/verified.json" && -s "$base/path_area/verified.json" ]];do sleep 20;done
python sim/overnight_recovery_credit/equal_budget.py "$base" fresh
python sim/overnight_fixed_cutter/score_fixed.py "$base" fresh

