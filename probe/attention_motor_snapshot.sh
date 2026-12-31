#!/usr/bin/env bash
set -euo pipefail
base=/media/raghav/HardDrive1/ActionTokenisation
case "${1:?study}" in
  expert) study=attention_expert; worker="$base/$study/worker"; dirs=(flow_cache vision);;
  inertia) study=attention_inertia; worker="$base/attention_motor/worker"; dirs=();;
  mini) study=attention_internal; worker="$base/attention_motor/worker"; dirs=();;
  *) exit 2;;
esac
root="$base/$study"
[[ $1 != mini ]] || root="$base/attention_motor/internal"
read -r host port < "$worker/address"
transport="ssh -p $port -i $HOME/.runpod/ssh/runpodctl-ssh-key -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o UserKnownHostsFile=$worker/known_hosts"
mkdir -p "$root/code"
rsync -aq -e "$transport" --include='/*.py' --include='/*.sh' --exclude='*' "root@$host:/workspace/$study/" "$root/code/"
if [[ ${#dirs[@]} -gt 0 ]];then
  for dir in "${dirs[@]}";do
    rsync -aq -e "$transport" "root@$host:/workspace/$study/$dir" "$root/"
  done
  bash sim/attention_expert/host.sh 'cd /workspace/attention_expert && find flow_cache vision -type f -print0 | sort -z | xargs -0 sha256sum' > "$root/fit_inputs.sha256"
  (cd "$root"; sha256sum --check --status fit_inputs.sha256)
fi
(cd "$root"; find code -type f -print0 | sort -z | xargs -0 sha256sum > code.sha256)
