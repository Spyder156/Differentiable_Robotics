#!/usr/bin/env bash
set -euo pipefail
role=$1
hdd=/media/raghav/HardDrive1/ActionTokenisation
study=${AKTOK_WORKER_STUDY:-dec28}
case "$study" in dec28|dec29|continuity|overnight_physics) ;; *) exit 2;; esac
folder="$hdd/${study}_workers/$role"
for attempt in {1..120}; do
 if addr=$(python artifacts/dec28/workers.py address "$role" 2>/dev/null); then
  read -r ip port <<< "$addr"
  if ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$folder/known_hosts" -i "$HOME/.runpod/ssh/runpodctl-ssh-key" -p "$port" "root@$ip" true; then printf '%s\n' "$addr" >"$folder/address"; break; fi
 fi
 sleep 5
done
rem=(bash artifacts/dec28/remote.sh "$role")
"${rem[@]}" 'mkdir -p /workspace/aktok/multichunk/code /root/.local/share/uv/python /workspace/dec28'
"${rem[@]}" 'nohup bash -c "export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libgles2 zstd rsync && python -m pip install --break-system-packages -q transformers==5.27.1 scipy==1.18.1 scikit-learn h5py threadpoolctl && touch /workspace/dec28/python_ready" </dev/null >/tmp/dec28-system.log 2>&1 &'
if [[ $role == clock ]]; then
 f=/workspace/aktok/multichunk/foundation
 "${rem[@]}" "mkdir -p $f/code $f/expected_C"
 tar -C "$hdd/full_chunks_dec25/worker/final/foundation" -cf - expected_C code protocol.json | "${rem[@]}" "tar -C $f --no-same-owner -xf -"
 tar -C sim/foundation -cf - stage_second_host.sh | "${rem[@]}" "tar -C $f --no-same-owner -xf - && cd $f && (nohup bash stage_second_host.sh </dev/null >stage.log 2>&1 &)"
fi
tar -C "$hdd/multichunk" -cf - code | "${rem[@]}" 'tar -C /workspace/aktok/multichunk --no-same-owner -xf -'
for item in vision sim; do
 while [[ ! -s "$hdd/dec28_workers/$item.tar.gz" ]];do sleep 3;done
 if [[ $role == vision && $item == sim ]]; then continue; fi
 "${rem[@]}" "tar -C / --no-same-owner -xzf - && touch /workspace/dec28/${item}_ready" <"$hdd/dec28_workers/$item.tar.gz"
done
"${rem[@]}" 'date -u > /workspace/dec28/staged'
