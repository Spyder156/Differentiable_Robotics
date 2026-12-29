#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
remote=(bash artifacts/dec28/remote.sh policy)
root=/workspace/clock_transfer
"${remote[@]}" "mkdir -p $root/{code,models,native,cache,logs}"
tar -C sim/overnight_clock_transfer -cf - transfer_design.py transfer_fit.py transfer_native.py transfer_score.py smoke_transfer.py source_replay.py run.sh | "${remote[@]}" "cd $root/code && tar --no-same-owner -xf -"
tar -C sim/overnight_physics_clock -cf - mixer.py arclength.py | "${remote[@]}" "cd $root/code && tar --no-same-owner -xf -"
tar -C sim/overnight_attention_actor -cf - vector.py | "${remote[@]}" "cd $root/code && tar --no-same-owner -xf -"
"${remote[@]}" "cd $root && bash code/run.sh fit && bash code/run.sh parity && bash code/run.sh native"
