#!/usr/bin/env bash
set -euo pipefail
h="${AKTOK_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation}/libero_backend_v1/pi"
r=/workspace/libero_backend_v1
until [[ -s "$h/worker/address" && -s "$h/worker/known_hosts" ]]; do sleep 3; done
read -r ip port <"$h/worker/address"
transport="ssh -T -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$h/worker/known_hosts -o ControlMaster=auto -o ControlPath=/tmp/aktok-libero-backend-v1-pi-control-$UID/session -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
base="root@$ip:$r/"
common=(rsync -rt --timeout=180 --partial-dir=.incoming -e "$transport" --exclude='*.partial' --exclude='*.tmp' --exclude='__pycache__/')
mkdir -p "$h/native" "$h/outputs" "$h/source" "$h/return_evidence"
while [[ ! -s "$h/worker/retired.json" ]]; do
  if [[ "${1:-receipts}" == data ]]; then
    "${common[@]}" --include='*/' --include='*.npz' --exclude='*' "${base}native/" "$h/native/" || true
    "${common[@]}" --include='*/' --include='*.npz' --exclude='*' "${base}return_evidence/" "$h/return_evidence/" || true
    "${common[@]}" --include='*/' --include='law.npz' --exclude='*' "${base}outputs/" "$h/outputs/" || true
  else
    "${common[@]}" --exclude='/source/parquet/' --exclude='/outputs/random/*/arrays/' --exclude='parameters/' --exclude='*optim*/' --exclude='*resume*/' --include='/*.json' --include='/gpu.txt' --include='/registry/' --include='/registry/***' --include='/code/' --include='/code/***' --include='/source/' --include='/source/*.json' --include='/native/' --include='/native/**/' --include='/native/**.json' --include='/native/paired_reset.ready' --include='/outputs/' --include='/outputs/**/' --include='/outputs/**.json' --include='/outputs/**.jsonl' --include='/return_evidence/' --include='/return_evidence/**/' --include='/return_evidence/**.json*' --include='/logs/' --include='/logs/**/' --include='/logs/**.log' --exclude='*' "$base" "$h/" || true
    python3 sim/libero_backend_v1_pi/audit.py "$h" || true
  fi
  sleep 15
done
