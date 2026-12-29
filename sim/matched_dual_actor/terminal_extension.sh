#!/usr/bin/env bash
set -euo pipefail
repo=$(pwd)
h=/media/raghav/HardDrive1/ActionTokenisation
parent=$h/matched_dual_actor/terminal
out=$h/matched_dual_actor/terminal_extension
safe=$h/matched_dual/credit/blind_extension
mkdir -p "$out"
test -s "$safe/observed.npz"
test -s "$parent/weights_lock.json"
if test -s "$out/decision_lock.json";then exit 0;fi
/usr/bin/python3 - "$parent" "$out" <<'PY'
import json,sys,hashlib
from pathlib import Path
parent,out=map(Path,sys.argv[1:])
original=json.loads((parent/'protocol.json').read_text())
p={'parent_weights_lock':hashlib.sha256((parent/'weights_lock.json').read_bytes()).hexdigest(),'interpretation':original['interpretation'],'design':'All policies and cutoffs inherited unchanged. The original eight paired returns had no disagreements. This supplementary cohort covers the 32 remaining instructions at the same native initialization 23, or the largest complete wave of 8 before time limit. No outcome-driven case or model selection.'}
(out/'protocol.json').write_text(json.dumps(p,indent=2)+'\n')
PY
tmp=$(mktemp -p "$out" --suffix=.tar)
tar -C "$parent" -cf - observer_direct.pt observer_turn.pt readout_direct.pt readout_turn.pt observer_direct_final100.pt observer_turn_final100.pt readout_direct_final100.pt readout_turn_final100.pt -C "$safe" observed.npz | bash sim/recovery_integration_model/remote.sh 'cd /tmp/matched_dual_clock_observer; export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; python terminal.py score --device cpu' > "$tmp"
tar --no-same-owner -xf "$tmp" -C "$out"
/usr/bin/python3 - "$parent" "$out" "$safe" <<'PY'
import json,hashlib,sys,datetime
from pathlib import Path
p,o,s=map(Path,sys.argv[1:])
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
orig=json.loads((p/'decision_lock.json').read_text());ext=json.loads((o/'decision_lock.json').read_text())
assert orig['weights']==ext['weights'] and not set(orig['ids'])&set(ext['ids'])
assert ext['observations_sha256']==sha(s/'observed.npz') and ext['decisions_sha256']==sha(o/'decisions.json')
r=dict(decision_lock_sha256=sha(o/'decision_lock.json'),decisions_sha256=ext['decisions_sha256'],rows=len(ext['ids']),
    identical_previously_frozen_checkpoints=True,verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(o/'decisions_verified.json').write_text(json.dumps(r,indent=2)+'\n')
PY
