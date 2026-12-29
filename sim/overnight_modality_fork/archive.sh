#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics OPENBLAS_NUM_THREADS=1
base=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation
r="$base/modality_fork"
until [[ -s "$r/predictions.json" && -s "$base/recovery_replication/verified.json" ]];do sleep 15;done
bash artifacts/dec28/remote.sh vision 'cd /workspace/encoder_ablation/modality_fork && sha256sum code/intervene.py sensors.npz camera_receipt.json protocol.json predictions.json' >"$r/producer.sha256"
for _ in {1..20};do
 if (cd "$r" && sha256sum --quiet -c producer.sha256);then break;fi
 sleep 10
done
(cd "$r" && sha256sum --quiet -c producer.sha256)
python sim/overnight_modality_fork/score_fork.py "$base"

