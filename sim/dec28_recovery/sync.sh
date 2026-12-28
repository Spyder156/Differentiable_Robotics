#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
route=$base/dec28_workers/recovery
read -r host port <"$route/address"
ssh_transport="ssh -o BatchMode=yes -o ConnectTimeout=15 -o UserKnownHostsFile=$route/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
remote=root@$host:/workspace/dec28_recovery
case "${1:?direction}" in
up)
  bash artifacts/dec28/remote.sh recovery 'mkdir -p /workspace/dec28_recovery/{code,source,logs}'
  rsync -rt -e "$ssh_transport" --exclude='__pycache__' sim/dec28_recovery/ "$remote/code/"
  rsync -rt -e "$ssh_transport" sim/grasp_identity/{twin,identity_generate}.py sim/grasp_branch/{native,generate}.py encoder/grasp_branch/{motor_policy,landmarks}.py "$remote/code/"
  rsync -rt -e "$ssh_transport" "$base/dec28_recovery/source/" "$remote/source/"
  ;;
down)
  mkdir -p "$base/dec28_recovery"
  exec 9>"$base/dec28_recovery/.mirror.lock"
  flock 9
  rsync -rt -e "$ssh_transport" --exclude='*.part' --exclude='__pycache__' --exclude='*.sock' "$remote/" "$base/dec28_recovery/"
  ;;
esac
