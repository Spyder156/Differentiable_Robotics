#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation
out="$h/continuity_events";worker="$h/continuity_workers/vision"
export AKTOK_WORKER_STUDY=continuity
r=(bash artifacts/dec28/remote.sh vision)
read -r ip port <"$worker/address"
s="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
sync(){ rsync -rt --partial --timeout=60 -e "$s" --exclude='/data/' --exclude='/pixels/' --exclude='/familiar/data/' --exclude='/familiar/code/' --exclude='*.part' --exclude='*.tmp' --exclude='__pycache__/' "root@$ip:/workspace/continuity_events/" "$out/"; }
while ! [[ -s "$out/causality.json" && -s "$out/familiar/main_summary.json" && -s "$out/films/index.json" ]];do sync || true;sleep 12;done
sync
mkdir -p "$out/familiar/data" "$out/familiar/code" "$out/data"
for f in data/design.json familiar/data/design.json familiar/code/PROTOCOL.md; do rsync -rt --timeout=45 -e "$s" "root@$ip:/workspace/continuity_events/$f" "$out/$f";done
"${r[@]}" 'cd /workspace/continuity_events && find models test_main test_pixel pixel_pairs predictions films familiar/models familiar/test_main familiar/predictions -type f | sort | xargs sha256sum' > "$out/remote_evidence.part"
(cd "$out" && sha256sum --quiet -c remote_evidence.part)
mv "$out/remote_evidence.part" "$out/remote_evidence.sha256"
touch "$out/copy.complete"
