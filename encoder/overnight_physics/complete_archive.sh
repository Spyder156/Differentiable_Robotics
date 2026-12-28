#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/overnight_physics/camera
read -r ip port <"$h/worker/address"
s="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile=$h/worker/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
until bash encoder/overnight_physics/remote.sh 'test -s /workspace/nightcam/results/archive_checksums.json';do sleep 35;done
for d in results material_data product_data code material_confirmation/material_data;do
  localname="$d"
  if [[ "$d" == material_confirmation/material_data ]];then localname=material_confirmation_data;fi
  mkdir -p "$h/$localname"
  rsync -rt --partial --timeout=150 --exclude='__pycache__' --exclude='*.partial*' -e "$s" "root@$ip:/workspace/nightcam/$d/" "$h/$localname/"
done
python_cmd=/home/raghav/miniconda3/bin/python
"$python_cmd" encoder/overnight_physics/archive.py "$h" verify
"$python_cmd" encoder/overnight_physics/present.py "$h"
MPLCONFIGDIR="$h/.mpl" "$python_cmd" encoder/overnight_physics/figure_pipeline.py "$h"
"$python_cmd" encoder/overnight_physics/verify_page.py "$h"
