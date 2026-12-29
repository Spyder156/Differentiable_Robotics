#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/encoder_ablation/token_recall
w=/workspace/encoder_ablation/token_recall
remote=(bash artifacts/dec28/remote.sh vision)
cat sim/overnight_token_recall/score.py | "${remote[@]}" "cat >$w/code/score.py"
cat sim/overnight_token_recall/yoked_score.py | "${remote[@]}" "cat >$w/supplement/yoked_score.py"
until [[ -s "$h/native.complete" ]];do sleep 25;done
"${remote[@]}" "cd $w && python code/score.py $w && sha256sum code/*.py parents/*.json donors/* models/*.pt source_probe/* original_camera.pt protocol.json donor_masks.json parity.json native/*.npz scores.json episode_digests.json verified.json" >"$h/producer.sha256"
until (cd "$h" && sha256sum -c --quiet producer.sha256);do sleep 20;done
until [[ -s "$h/yoked/native.complete" ]];do sleep 25;done
"${remote[@]}" "cd $w && PYTHONPATH=$w/code python supplement/yoked_score.py $w && sha256sum supplement/*.py yoked/native/*.npz yoked/{protocol,results,trials,episode_digests}.json" >"$h/yoked/producer.sha256"
until (cd "$h" && sha256sum -c --quiet yoked/producer.sha256);do sleep 20;done
PYTHONPATH=sim/overnight_token_recall python sim/overnight_token_recall/yoked_score.py "$h"
(cd "$h" && sha256sum -c --quiet producer.sha256 && sha256sum -c --quiet yoked/producer.sha256 && cat producer.sha256 yoked/producer.sha256 >verified_producer.sha256)
