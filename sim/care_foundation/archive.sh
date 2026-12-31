#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation/care_study
lane=${AKTOK_CARE_LANE:-foundation}
read -r host port < <(python3 sim/care_foundation/worker.py address)
mkdir -p "$base/$lane/raw"
sshcmd="ssh -o BatchMode=yes -o ConnectTimeout=12 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$base/workers/$lane/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
rsync -rt --partial --exclude='*.part' --exclude=__pycache__ -e "$sshcmd" "root@$host:/workspace/care_foundation/" "$base/$lane/raw/"
