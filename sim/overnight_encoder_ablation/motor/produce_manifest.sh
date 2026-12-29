#!/usr/bin/env bash
set -euo pipefail
cd "$1"
mkdir -p motor_verification
until [[ -s motor.complete && -s camera_precision.complete && -s camera_precision/masks/complete ]]; do sleep 20; done
{
  find actor_runtime motor -type f ! -path '*/__pycache__/*' ! -name '*.part' -print0
  find ordered/{models,locks,native} static/{models,locks,native} camera_precision -type f ! -path '*/logs/*' ! -name '*.part' -print0
  for arm in ordered static; do
    printf '%s\0' "$arm"/{data/design.json,data/projections.npz,motor_source.json,motor_camera_parity.json,export.json,sensor_pairs.npz} "weights/$arm.pt"
  done
  printf '%s\0' source_batch_protocol.json motor_protocol.json motor_scores.json motor_rows.json motor_prefixes.json motor.complete camera_precision.complete pixel_protocol.json
} | sort -zu | xargs -0 -r sha256sum > motor_verification/producer.part
mv motor_verification/producer.part motor_verification/producer.sha256
