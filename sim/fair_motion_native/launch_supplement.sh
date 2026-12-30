#!/usr/bin/env bash
set -euo pipefail
arm=$1
out=$2
port=$3
host=$4
key=$5
until=$6
width=$7
if [[ $arm = intact ]]; then
  while systemctl --user is-active --quiet aktok-fair-literal-native; do
    if (( $(date +%s) >= until )); then exit 0; fi
    sleep 10
  done
fi
exec /usr/bin/python3 -u sim/fair_motion_native/transport.py --name "$arm" --study "$arm" --remote /tmp/aktok_fair_motion_supplement --out "$out" --identity "$key" --host "$host" --ssh-port "$port" --native-port 27820 --width "$width" --until "$until"
