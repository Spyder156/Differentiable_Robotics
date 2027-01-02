#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/equal_backends/pi05
root=/workspace/full_pi_pilot
until bash sim/full_pi_pilot/host.sh "test -s $root/runtime.json && test -s $root/source/verified.json";do sleep 12;done
if [[ ! -s "$h/kickoff.json" ]];then
  bash sim/equal_backends/pi05/launch.sh stock 8
  bash sim/equal_backends/pi05/launch.sh turn 8
  date -u '+{"enrolled_arms":["stock","turn"],"initial_nonzero_cap":8,"utc":"%FT%TZ"}' > "$h/kickoff.json"
fi
