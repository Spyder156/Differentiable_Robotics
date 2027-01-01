#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/intention_study
read -r ip port < "$h/worker/address"
transport="ssh -p $port -i $HOME/.runpod/ssh/runpodctl-ssh-key -o BatchMode=yes -o ServerAliveInterval=12 -o UserKnownHostsFile=$h/worker/known_hosts"
syncsrc=(rsync -raq --partial --exclude='*.part' -e "$transport")
mkdir -p "$h/no_prior"
while :; do
  "${syncsrc[@]}" --exclude='/features/' root@"$ip":/workspace/intention_study/no_prior/ "$h/no_prior/"
  [[ -s "$h/no_prior/readout_complete.json" ]] && break
  sleep 8
done
"${syncsrc[@]}" root@"$ip":/workspace/intention_study/no_prior/ "$h/no_prior/"
bash sim/intention_study/host.sh 'cd /workspace/intention_study && find no_prior -type f -print0 | sort -z | xargs -0 sha256sum' > "$h/no_prior/producer.sha256.part"
(cd "$h" && sha256sum --quiet -c no_prior/producer.sha256.part)
mv "$h/no_prior/producer.sha256.part" "$h/no_prior/producer.sha256"
for file in no_prior_motor.py train_no_prior.py train_no_prior_evaluate.py no_prior_roster.json; do
   "${syncsrc[@]}" root@"$ip":/workspace/intention_study/code/"$file" "$h/no_prior/"
done
/home/raghav/miniconda3/bin/python sim/intention_study/train_no_prior_reader.py "$h"
# Wait only on the other team's independently archived physical states; this uses no GPU.
until test -s "$h/native/no_prior/verified.json"; do sleep 30; done
/home/raghav/miniconda3/bin/python sim/intention_study/train_no_prior_reader.py "$h"
