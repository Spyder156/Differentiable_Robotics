#!/usr/bin/env bash
set -euo pipefail
p=/media/raghav/HardDrive1/ActionTokenisation/attention_resume_20270101
read -r host port < "$p/address"
dest="$p/final_spool";mkdir -p "$dest"
ss="ssh -T -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$p/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
# Preserve the run spools. Blinded endpoints remain inside the restricted recovery directory.
chmod 700 "$dest"
for root in attention_confirmation attention_arrival attention_native; do
    if bash sim/attention_resume/host.sh "test -d /workspace/$root"; then
        mkdir -p "$dest/$root"
        rsync -rt --partial --timeout=40 --exclude='*.part*' --exclude='jit/' --exclude='calibration/' --exclude='dino/' --exclude='encoder_v1c/' --exclude='arrived/' --exclude='*.sock' -e "$ss" "root@$host:/workspace/$root/" "$dest/$root/"
    fi
done
