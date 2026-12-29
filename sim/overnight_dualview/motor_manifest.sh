#!/usr/bin/env bash
set -euo pipefail
cd "$1";arm=$2
until [[ -s "outputs/$arm/complete" && -s "outputs/$arm/fit.complete" ]];do sleep 15;done
{
  find code actor_runtime -type f ! -name '*.pyc' ! -name '*.part' -print0
  find "source/data/$arm/episodes" -type f -name "*.npz" -print0
  find "outputs/$arm"/{models,native,locks} -type f ! -name '*.part' -print0
  printf '%s\0' motor_protocol.json source/{motor_protocol.json,design.json} "source/$arm"/{weights.pt,front_projection.npz,wrist_projection.npz,sensor_pairs.npz,source_ready.json,episode_digests.json,exterior_source_parity.json}
  printf '%s\0' "outputs/$arm"/{complete,fit.complete,source_repeat.json,source_dual.json,early_control_parity.json,rows.json,prefixes.json,scores.json,sensor_parity.json}
  for file in text_clip.npz tasks.json dinov2_base_config.json sim_client.py server.py sim_server.py grasp_state.py native_probe.py;do printf '%s\0' "inputs/$file";done
} | sort -zu | xargs -0 -r sha256sum > "outputs/$arm/producer.part"
mv "outputs/$arm/producer.part" "outputs/$arm/producer.sha256"
