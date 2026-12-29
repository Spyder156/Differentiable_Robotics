#!/usr/bin/env bash
set -euo pipefail
root=$1;receipt=$2;arm=$3
mkdir -p "$root"
read -r host port < "$receipt/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=12 -o UserKnownHostsFile=$receipt/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
remote="root@$host:/workspace/overnight_dualview/"
code=$(cd "$(dirname "$0")" && pwd)
until [[ -s "$root/verified.json" ]];do
  # Source episodes already arrive through the acquisition owner's checked HDD stream.
  rsync -rlt --timeout=120 --partial-dir=.incomplete --exclude='__pycache__/' --exclude='*.part' --exclude='*.mutex' \
    --exclude='/source/data/' --exclude='/source/*/sensor_pairs.npz' --exclude='/source/*/episode_digests.json' --exclude='/source/*/source_ready.json' --exclude='/source/*/wrist_projection.npz' --exclude='/source/*/exterior_source_parity.json' --exclude='/logs/'  --exclude='outputs/*/logs/' \
    --include='/outputs/***' --include='/inputs/***' --include='/source/***' --include='/code/***' --include='/actor_runtime/***' \
    --include='/motor_protocol.json' --exclude='*' -e "$transport" "$remote" "$root/" || true
  if [[ -s "$root/outputs/$arm/producer.sha256" ]];then
    PYTHONPATH="$code" python "$code/score_archive.py" "$root" "$arm" && break
  fi
  sleep 40
done
