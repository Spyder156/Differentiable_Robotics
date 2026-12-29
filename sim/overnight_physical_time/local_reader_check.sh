#!/usr/bin/env bash
set -euo pipefail
root=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/physical_time
until [[ -s "$root/local_verification.json" ]];do sleep 20;done
"${1:-python}" sim/overnight_physical_time/verify_reader.py "$root" --complete
