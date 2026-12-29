#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 AKTOK_WORKER_STUDY=overnight_physics
r=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation
w=/workspace/encoder_ablation
remote=(bash artifacts/dec28/remote.sh vision)
cat sim/overnight_encoder_ablation/motor/lift_score.py | "${remote[@]}" "cat >$w/motor/lift_score.py"
until [[ -s "$r/lift_fork/native.complete" ]];do sleep 30;done
"${remote[@]}" "cd $w && python motor/lift_score.py $w && sha256sum motor/lift_fork.py motor/lift_score.py lift_fork/protocol.json lift_fork/scores.json lift_fork/outcomes.json lift_fork/native/*.npz" >"$r/lift_fork/producer.sha256"
until (cd "$r" && sha256sum -c --quiet lift_fork/producer.sha256);do sleep 30;done
python sim/overnight_encoder_ablation/motor/lift_score.py "$r"
(cd "$r" && sha256sum -c --quiet lift_fork/producer.sha256 && cp lift_fork/producer.sha256 lift_fork/verified.sha256)
