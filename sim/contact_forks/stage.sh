#!/usr/bin/env bash
set -euo pipefail
archive=/media/raghav/HardDrive1/ActionTokenisation
foundation="$archive/multichunk/foundation"
bundle="$archive/full_chunks_dec25/worker"
identity="$HOME/.runpod/ssh/runpodctl-ssh-key"
e=(ssh -o BatchMode=yes -i "$identity" -p 10318 root@176.124.69.197)
b=(ssh -o BatchMode=yes -i "$identity" -p 16928 root@176.124.69.197)
base=/workspace/aktok/multichunk/foundation
"${e[@]}" "mkdir -p $base/code $base/parity $base/expected_C /workspace/aktok/multichunk/contact_forks/logs /root/.local/share/uv/python"
"${b[@]}" "tar -C $base -cf - expected_C code protocol.json" | "${e[@]}" "tar -C $base -xf -"
tar -C sim/foundation -cf - stage_second_host.sh launch_cross_device.sh pin_runtime.sh cross_device.py | "${e[@]}" "tar -C $base/parity -xf -"
"${e[@]}" "echo E > $base/parity/node.txt; cd $base; nohup bash parity/stage_second_host.sh </dev/null > stage.log 2>&1 &"
"${e[@]}" "nohup bash -c 'python -m pip install --break-system-packages -q transformers==5.27.1 scipy==1.18.1 && touch /workspace/aktok/multichunk/contact_forks/python_ready' </dev/null >/tmp/aktok_contact_python.log 2>&1 &"
"${b[@]}" "tar -C /workspace/aktok/multichunk -cf - code" | "${e[@]}" "tar -C /workspace/aktok/multichunk -xf -"
tar -C "$bundle" -cf - cpython-3.8.20-linux-x86_64-gnu | "${e[@]}" "tar -C /root/.local/share/uv/python -xf -"
tar -C "$bundle/runtime" -cf - aktok encoder sim | "${e[@]}" 'tar -C /workspace -xf -'
"${e[@]}" "date -u > $base/parity/runtime_copied; cd $base/parity; bash launch_cross_device.sh >run.log 2>&1"
