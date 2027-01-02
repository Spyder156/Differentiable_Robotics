#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/libero_backend_v1/act
mode="$1"
until test -s "$h/worker/address"; do sleep 4; done
read -r ip port <"$h/worker/address"
remote="root@$ip:/workspace/standard_act/"
transport="ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=12 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$h/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
while ! test -e "$h/worker/retired.json"; do
 if [[ "$mode" == evidence ]]; then
   rsync -rt --timeout=60 --exclude='*.part' --include='/capture/***' --include='/action_credit/' --include='/action_credit/**/' --include='/action_credit/code/***' --include='/neutral_clock/' --include='/neutral_clock/**/' --include='/neutral_clock/code/***' --include='/volume/' --include='/volume/**/' --include='/volume/code/***' --include='/volume/*.log' --include='/warm/' --include='/warm/**/' --include='/warm/code/***' --include='/intermediate_timing/' --include='/intermediate_timing/**/' --include='/intermediate_timing/code/***' --include='/followup/' --include='/followup/**/' --include='/followup/code/***' --include='/followup/*.log' --include='/wide/' --include='/wide/**/' --include='/wide/code/***' --include='/wide/logs/***' --include='/logs/***' --include='/registry/***' --include='/code/***' --include='/profiles/***' --include='/source/' --include='/source/verified.json' --include='/source/meta/***' --include='/stats.json' --include='/models/' --include='/models/*.json' --include='/runs/**/' --include='/return/**/' --include='*.json' --exclude='*' -e "$transport" "$remote" "$h/" || true
 else
   rsync -rt --partial --partial-dir=.rsync-partial --timeout=120 --exclude='*.part' --exclude='/followup/seed22/cursors/***' --include='/action_credit/***' --include='/neutral_clock/***' --include='/volume/***' --include='/warm/***' --include='/intermediate_timing/***' --include='/followup/***' --include='/wide/***' --include='/models/***' --include='/runs/***' --include='/return/***' --exclude='*' -e "$transport" "$remote" "$h/" || true
 fi
 sleep 35
done
