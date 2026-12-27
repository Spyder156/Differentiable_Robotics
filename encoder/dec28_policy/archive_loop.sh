#!/bin/bash
set -euo pipefail
project=/home/raghav/workspace/research-vault-projects/Action-Tokenisation
hdd=/media/raghav/HardDrive1/ActionTokenisation/dec28_policy
cd "$project"
exec 9>"$hdd/.mirror.lock"
flock -n 9 || exit 0
while :; do
  if bash encoder/dec28_policy/archive.sh; then
    if [[ -s $hdd/archive_receipt.json && -s $hdd/evidence.sha256 ]]; then
      if (cd "$hdd" && sha256sum --quiet -c evidence.sha256); then
        date -u '+%FT%TZ' > "$hdd/archive_verified.txt"
        break
      fi
    fi
  fi
  sleep 180
done
