#!/usr/bin/env bash
set -eu
cd /home/raghav/workspace/research-vault-projects/Action-Tokenisation
archive=/media/raghav/HardDrive1/ActionTokenisation/dec28_recovery
until test -s "$archive/visual_goal_replication.complete";do bash sim/dec28_recovery/sync.sh down || true;test -s "$archive/visual_goal_replication.complete" || sleep 25;done
bash sim/dec28_recovery/sync.sh down
