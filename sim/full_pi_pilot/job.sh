#!/usr/bin/env bash
# A shared lease covers every fit, native evaluation and checkpoint transfer.
# New productive jobs close before the stop margin; archive jobs can finish draining.
set -euo pipefail
cd /workspace/full_pi_pilot
type=$1
shift
mkdir -p activity
exec 9>>activity/work.lock
flock -s 9
if [[ "$type" != archive && -e stop_new_work ]]; then exit 75; fi
exec "$@"
