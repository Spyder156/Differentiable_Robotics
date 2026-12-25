#!/usr/bin/env bash
set -euo pipefail
: "${FOUNDATION_REMOTE:?RunPod SSH user and address}"
: "${FOUNDATION_PORT:?RunPod SSH port}"
archive="${FOUNDATION_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation}/reference5"
mkdir -p "$archive"
exec 8>>"$archive/.mirror.mutex"
flock -n 8 || exit 0
ssh_command="ssh -o BatchMode=yes -o ConnectTimeout=15 -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $FOUNDATION_PORT"
while true; do
  if rsync -rt --delay-updates --exclude='*.mutex' --exclude='*.part' --exclude='*.sock' -e "$ssh_command" \
      "$FOUNDATION_REMOTE:/workspace/aktok/multichunk/foundation/reference5/" "$archive/"; then
    if [ -s "$archive/complete" ] && [ -s "$archive/metrics.json" ]; then
      python -c 'import json,sys; assert json.load(open(sys.argv[1]))["overall"]["n"] == 32' "$archive/metrics.json"
      break
    fi
  fi
  sleep 45
done
