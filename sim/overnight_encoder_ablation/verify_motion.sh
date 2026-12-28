#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics
camera="$root/encoder_ablation"
folder="$camera/motion_readout"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
until [[ -s "$folder/scores.json" && -s "$folder/static_example.npz" ]];do sleep 30;done
export AKTOK_WORKER_STUDY=overnight_physics
bash artifacts/dec28/remote.sh vision 'cd /workspace/encoder_ablation && sha256sum motion_readout/{protocol.json,scores.json,*_predictions.npz,*_example.npz}' >"$folder/producer.sha256"
until (cd "$camera" && sha256sum --quiet -c motion_readout/producer.sha256);do sleep 25;done
python sim/overnight_encoder_ablation/motion_compare.py "$camera"
python artifacts/overnight_physics/draw_camera_changes.py "$root"
python artifacts/overnight_physics/build_reader.py "$root"
sha256sum "$folder/paired_scores.json" "$root/reader/camera-motion.png" "$root/reader/camera-motion.pdf" >"$folder/local.sha256"
