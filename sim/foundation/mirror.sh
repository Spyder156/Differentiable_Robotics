#!/usr/bin/env bash
set -euo pipefail
: "${FOUNDATION_REMOTE:?RunPod SSH user and address}"
: "${FOUNDATION_PORT:?RunPod SSH port}"
output="${FOUNDATION_ARCHIVE:-/media/raghav/HardDrive1/ActionTokenisation/multichunk/foundation}"
python="${FOUNDATION_PYTHON:-python}"
remote_root=/workspace/aktok/multichunk/foundation
code_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$output" "$output/clock_models" "$output/upstream"
ssh_command="ssh -o BatchMode=yes -o ConnectTimeout=15 -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $FOUNDATION_PORT"
exec 9>"$output/.mirror.lock"
flock -n 9 || exit 0
rsync -rt -e "$ssh_command" --include='geometry_s11.*' --include='free_s11.*' --exclude='*' \
  "$FOUNDATION_REMOTE:/workspace/aktok/multichunk/models/" "$output/clock_models/"
rsync -rt -e "$ssh_command" --include='uv.lock' --include='pyproject.toml' --exclude='*' \
  "$FOUNDATION_REMOTE:$remote_root/upstream/" "$output/upstream/"
while true; do
  if rsync -rt --delay-updates --exclude='upstream/' --exclude='assets/pi05_libero/params/' --exclude='*.part' \
       --exclude='__pycache__/' --exclude='*.lock' --exclude='*.sock' -e "$ssh_command" \
       "$FOUNDATION_REMOTE:$remote_root/" "$output/"; then
    "$python" "$code_dir/analysis.py" "$output" --viewer
    "$python" "$code_dir/evidence.py" "$output"
    if [ -f "$output/native/wave2/complete" ]; then break; fi
  fi
  sleep 45
done
