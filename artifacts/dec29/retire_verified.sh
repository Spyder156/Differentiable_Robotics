#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=dec29
role=$1
r=/media/raghav/HardDrive1/ActionTokenisation/dec29_workers/$role
case "$role" in clock) need=(archive.verified additional_work.verified);;
    vision|recovery) need=(archive.verified additional_work.verified);;
    *) exit 2;;
esac
exec 9>"$r/retire.lock"
flock -n 9 || exit 2
while :;do
    ready=true
    for f in "${need[@]}";do if [[ ! -s "$r/$f" ]];then ready=false;fi;done
    if "$ready";then break;fi
    sleep 45
done
for i in {1..6};do
    if python artifacts/dec28/workers.py retire "$role";then exit 0;fi
    sleep 20
done
exit 1
