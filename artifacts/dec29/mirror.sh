#!/usr/bin/env bash
set -euo pipefail
role=$1
case "$role" in
  vision) src=dec29_path_demo; local_study=dec29_path_demo ;;
  clock) src=dec29_clock; local_study=dec29_path_clock ;;
  recovery) src=dec29_joint_pixels; local_study=dec29_joint_pixels ;;
  *) exit 2 ;;
esac
root=/media/raghav/HardDrive1/ActionTokenisation
receipt="$root/dec29_workers/$role"
read -r addr port <"$receipt/address"
mkdir -p "$root/$local_study"
transport="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$receipt/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
omit=(--exclude='*.part' --exclude='*.tmp' --exclude='__pycache__/' --exclude='smoke/')
if [[ "$role" == recovery ]]; then
    omit+=(--exclude='/cache/*.npy' --exclude='/cache/*.npz' --exclude='/shards/' --exclude='/parents/' --exclude='/encoder_v1c_step6000.pt' --exclude='/text_clip.npz')
fi
rsync -rlt --safe-links --partial-dir=.partial --timeout=100 "${omit[@]}" -e "$transport" "root@$addr:/workspace/$src/" "$root/$local_study/"
