#!/usr/bin/env bash
# Resumable staging for individually receipted workers. All large files stay on the HDD.
set -euo pipefail
export AKTOK_WORKER_STUDY=dec29
role=$1; shift
case "$role" in clock|policy|vision|recovery) ;; *) exit 2 ;; esac
root=/media/raghav/HardDrive1/ActionTokenisation
receipt="$root/dec29_workers/$role"
read -r addr port < "$receipt/address"
remote=(bash artifacts/dec28/remote.sh "$role")
transport="ssh -o BatchMode=yes -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o ConnectTimeout=12 -o UserKnownHostsFile=$receipt/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
for item in "$@"; do
    case "$item" in sim|vision) ;; *) exit 2 ;; esac
    unpack="$root/dec29_workers/cache/$item"
    mkdir -p "$unpack"
    (
        flock 9
        if [[ ! -f "$unpack/.complete" ]];then
            tar -xzf "$root/dec28_workers/$item.tar.gz" -C "$unpack" --no-same-owner
            touch "$unpack/.complete"
        fi
    ) 9>"$unpack/.lock"
    # Archive paths are rooted in workspace and the simulator's standalone Python runtime.
    for attempt in {1..12}; do
        if rsync -rltz --partial-dir=.aktok-partial --timeout=45 --exclude='/.complete' --exclude='/.lock' -e "$transport" "$unpack/" "root@$addr:/"; then
            "${remote[@]}" "mkdir -p /workspace/dec28 && touch /workspace/dec28/${item}_ready"
            break
        fi
        if [[ "$attempt" == 12 ]]; then exit 1; fi
        sleep 2
    done
done
