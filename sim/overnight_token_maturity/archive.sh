#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
h=/media/raghav/HardDrive1/ActionTokenisation
r="$h/overnight_physics/token_maturity";w=/workspace/token_maturity
mkdir -p "$r"
rec="$h/overnight_physics_workers/recovery"
remote=(bash artifacts/dec28/remote.sh recovery)
read -r host port <"$rec/address"
transport="ssh -o BatchMode=yes -o ConnectTimeout=14 -o ServerAliveInterval=10 -o UserKnownHostsFile=$rec/known_hosts -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $port"
tar -C sim/overnight_token_maturity -cf - score_maturity.py reset_positions.py | "${remote[@]}" "cd $w && mkdir -p audit && cd audit && tar --no-same-owner -xf -"
while [[ ! -s "$r/native.complete" ]];do
 rsync -rlt --timeout=120 --partial-dir=.incomplete --exclude=inputs --exclude='__pycache__/' --exclude='*.part' -e "$transport" "root@$host:$w/" "$r/" || true
 if [[ ! -s "$r/native.complete" ]];then sleep 25;fi
done
envline="export PYTHONPATH=$w/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt"
"${remote[@]}" "cd $w && $envline && python audit/score_maturity.py $w && python audit/reset_positions.py $w && sha256sum audit/*.py code/*.py models/*.pt parents/*.json source_probe/* native/*.npz protocol.json parity.json scores.json reset_positions.json outcomes.json pairs.json episode_digests.json" >"$r/producer.sha256"
for attempt in {1..8};do
 rsync -rlt --timeout=140 --partial-dir=.incomplete --exclude=inputs --exclude='__pycache__/' --exclude='*.part' -e "$transport" "root@$host:$w/" "$r/" || true
 if (cd "$r" && sha256sum --quiet -c producer.sha256);then break;fi
 sleep 10
done
(cd "$r" && sha256sum --quiet -c producer.sha256)
ln -sfn ../physical_time/inputs "$r/inputs"
python sim/overnight_token_maturity/score_maturity.py "$r"
(cd "$r" && sha256sum --quiet -c producer.sha256)
python - "$r" <<'PY'
import hashlib,json,sys
from pathlib import Path
r=Path(sys.argv[1]);s=json.loads((r/"scores.json").read_text());assert s["physical_rollouts"]==480
record=dict(physical_rollouts=s["physical_rollouts"],common_initials_and_prefixes=s["matched_phase_comparisons"],digest_count=len((r/"producer.sha256").read_text().splitlines()),manifest=hashlib.sha256((r/"producer.sha256").read_bytes()).hexdigest(),independent_hdd_rescore=True)
p=r/"verified.json";tmp=p.with_suffix(".part");tmp.write_text(json.dumps(record,indent=2));tmp.replace(p)
PY
