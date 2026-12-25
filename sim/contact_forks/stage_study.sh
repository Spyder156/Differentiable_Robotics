#!/usr/bin/env bash
set -euo pipefail
identity="$HOME/.runpod/ssh/runpodctl-ssh-key"
ssh_e=(ssh -o BatchMode=yes -i "$identity" -p 10318 root@176.124.69.197)
remote=/workspace/aktok/multichunk/contact_forks
study=/media/raghav/HardDrive1/ActionTokenisation/full_chunks_dec25
archive="$study/contact_forks";mkdir -p "$archive/code"
cp sim/contact_forks/{collect.py,compare.py,launch.sh,README.md} sim/foundation_outcomes/{branch_fit.py,deploy.py} encoder/foundation_clock/{native.py,score.py} encoder/foundation_scale/query_replay.py "$archive/code/"
cp "$study/foundation_outcomes/protocol.json" "$archive/uniform_protocol.json"
cp "$study/unseen_instructions/protocol.json" "$archive/novel_protocol.json"
cp "$study/unseen_instructions/"{new_language.npz,language_parity.json} "$archive/"
tar -C "$archive" -cf - code uniform_protocol.json novel_protocol.json new_language.npz language_parity.json | "${ssh_e[@]}" "tar -C $remote -xf -"
"${ssh_e[@]}" "cd $remote; nohup bash code/launch.sh < /dev/null > logs/study.log 2>&1 &"
while [[ ! -e "$study/foundation_outcomes/heads/paired.json" ]]; do sleep 12; done
"${ssh_e[@]}" 'mkdir -p /workspace/aktok/multichunk/uniform_contact_control'
tar -C "$study/foundation_outcomes" -cf - pairs heads protocol.json | "${ssh_e[@]}" "tar -C /workspace/aktok/multichunk/uniform_contact_control -xf - && touch $remote/uniform.complete"
