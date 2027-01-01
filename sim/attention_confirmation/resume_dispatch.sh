#!/usr/bin/env bash
set -euo pipefail
remote=(bash sim/attention_resume/host.sh)
root=/workspace/attention_confirmation
until "${remote[@]}" "test -f $root/inputs.ready"; do sleep 10; done
"${remote[@]}" "cat > $root/native_inputs.sha256" < /media/raghav/HardDrive1/ActionTokenisation/attention_confirmation/native_inputs.sha256
tar -C sim/attention_confirmation -cf - run.py resume_native.sh parity.py | "${remote[@]}" "tar --no-same-owner -C $root -xf -"
archive=/media/raghav/HardDrive1/ActionTokenisation/attention_motor/native/producer/code
tar -C "$archive" -cf - sim_client.py sim_server.py | "${remote[@]}" "tar --no-same-owner -C $root -xf -"
"${remote[@]}" "cd $root; { nohup flock -n native_service.lock bash resume_native.sh >native_service.log 2>&1 </dev/null & }"
