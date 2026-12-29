#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
r="$h/overnight_physics_workers/recovery";out="$h/overnight_physics/physical_time"
export AKTOK_WORKER_STUDY=overnight_physics
until [[ -s "$out/remote_complete.json" ]];do
 [[ ! -s "$r/worker_retired.json" ]] || exit 0
 sleep 25
done
read -r ip port < "$r/address"
conn="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o UserKnownHostsFile=$r/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
for n in 1 2 3;do
 if rsync -rt --partial-dir=.incomplete --timeout=100 --exclude='__pycache__' --exclude='*.part' --exclude='/data/' --exclude='/legacy/' --exclude='*/inputs' -e "$conn" "root@$ip:/workspace/physical_time/" "$out/" &&
     /usr/bin/python3 sim/overnight_physical_time/archive_time.py verify "$out";then
   # A second study shares this receipted worker after our native simulators finish.
   # Its owner publishes this HDD marker only after independently verifying its final archive.
   until [[ -s "$h/overnight_physics/token_maturity/verified.json" ]];do
     [[ ! -s "$r/worker_retired.json" ]] || exit 0
     sleep 20
   done
   /usr/bin/python3 -m json.tool "$h/overnight_physics/token_maturity/verified.json" >/dev/null
   until [[ -s "$h/overnight_physics/short_holdout/recovery_release.json" ]]; do
     [[ ! -s "$r/worker_retired.json" ]] || exit 0
     sleep 20
   done
   /usr/bin/python3 -m json.tool "$h/overnight_physics/short_holdout/recovery_release.json" >/dev/null
   /usr/bin/python3 artifacts/dec28/workers.py retire recovery
   [[ -s "$r/worker_retired.json" ]]
   exit 0
 fi
 sleep 15
done
exit 1
