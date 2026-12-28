#!/usr/bin/env bash
set -eu
cd /home/raghav/workspace/research-vault-projects/Action-Tokenisation
archive=/media/raghav/HardDrive1/ActionTokenisation/dec28_recovery
until test -s "$archive/followup.complete";do bash sim/dec28_recovery/sync.sh down || true;test -s "$archive/followup.complete" || sleep 35;done
bash sim/dec28_recovery/sync.sh down
