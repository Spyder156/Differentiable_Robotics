#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
r=$h/overnight_physics_workers
until [[ -s $r/recovery/address ]];do sleep 4;done
src=(bash artifacts/dec28/remote.sh policy);dst=(bash artifacts/dec28/remote.sh recovery)
read -r ip port <"$r/policy/address";tmp=/dev/shm/physicaltime_tape_relay
"${dst[@]}" "umask 077;mkdir -p $tmp /workspace/physical_time/legacy_tapes;ssh-keygen -q -t ed25519 -N '' -C physical-time-one-tape-read -f $tmp/key"
"${dst[@]}" "cat >$tmp/known_hosts" <"$r/policy/known_hosts"
cleanup(){ "${src[@]}" "sed -i '/ physical-time-one-tape-read\$/d' /root/.ssh/authorized_keys" || true;"${dst[@]}" "test ! -f $tmp/key || unlink $tmp/key" || true; }
trap cleanup EXIT
"${dst[@]}" "cat $tmp/key.pub" | "${src[@]}" 'IFS= read -r pub;printf '\''restrict,command="/usr/bin/tar -C /workspace/overnight_joint -cf - native/fixed_11_fixed seconds/models seconds/locks seconds/protocol.json" %s\n'\'' "$pub" >> /root/.ssh/authorized_keys'
"${dst[@]}" "set -o pipefail;ssh -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$tmp/known_hosts -i $tmp/key -p $port root@$ip transfer | tar --no-same-owner -C /workspace/physical_time/legacy_tapes -xf - && touch /workspace/physical_time/tapes.ready"
