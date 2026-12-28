#!/usr/bin/env bash
set -eu
cd /home/raghav/workspace/research-vault-projects/Action-Tokenisation
archive=/media/raghav/HardDrive1/ActionTokenisation/dec28_recovery
until test -s "$archive/science.complete";do
  bash sim/dec28_recovery/sync.sh down || true
  if ! test -s "$archive/science.complete";then sleep 45;fi
done
bash sim/dec28_recovery/sync.sh down
