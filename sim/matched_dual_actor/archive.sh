#!/usr/bin/env bash
set -euo pipefail
repo=$(pwd)
h=/media/raghav/HardDrive1/ActionTokenisation
out=$h/matched_dual_actor
remote=(bash "$repo/sim/matched_dual_actor/remote.sh")
py=/home/raghav/miniconda3/bin/python
r=/workspace/matched_dual
until "${remote[@]}" "test -e $r/mature/analysis.complete && test -e $r/mature/gripper.complete"; do sleep 15; done
# Transfer finished derived outputs only. The source feature bank is already verified on the HDD.
"${remote[@]}" "cd $r && tar --blocking-factor=1 -cf - models audit credit_audit gripper code fit.log fit.complete gripper.log example.json mature/models mature/audit mature/credit_audit mature/gripper mature/fit.log mature/final_audit.log mature/fit.complete mature/analysis.complete mature/gripper.complete mature/example.json" | tar --no-same-owner -C "$out" -xf -
"$py" sim/matched_dual_actor/summary.py "$h"
"$py" sim/matched_dual_actor/summary.py "$h" --mature
"$py" sim/matched_dual_actor/reader.py "$h"
"$py" sim/matched_dual_actor/verify_reader.py "$out"
"$py" sim/matched_dual_actor/archive.py "$out"
