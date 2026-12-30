#!/usr/bin/env bash
set -euo pipefail
folder=$1
until=$2
while [[ ! -f "$folder/intact/models/family_11_2400.json" ]]; do
  if (( $(date +%s) >= until )); then exit 0; fi
  sleep 7
done
exec /usr/bin/python3 sim/fair_motion_native/reserve.py --seal --registry sim/fair_motion_study/reserve_protocol.json --models "$folder/intact/models" --out "$folder/native/reserve/weights_lock.json"
