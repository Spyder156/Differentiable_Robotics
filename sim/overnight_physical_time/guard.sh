#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
h=/media/raghav/HardDrive1/ActionTokenisation
r="$h/overnight_physics_workers/recovery";out="$h/overnight_physics/physical_time"
[[ ! -s $r/worker_retired.json ]] || exit 0
date -u > "$out/budget_guard.txt"
/usr/bin/python3 artifacts/dec28/workers.py retire recovery
