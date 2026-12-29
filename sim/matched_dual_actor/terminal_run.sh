#!/usr/bin/env bash
set -euo pipefail
repo=$(pwd)
h=/media/raghav/HardDrive1/ActionTokenisation
out=$h/matched_dual_actor/terminal
src=$h/matched_dual/credit/primary
obs=$h/matched_dual/credit/blind_forks
ssh=(bash "$repo/sim/recovery_integration_model/remote.sh")
r=/tmp/matched_dual_clock_observer
mkdir -p "$out"
cp "$repo/sim/matched_dual_actor/terminal_protocol.json" "$out/protocol.json"
"${ssh[@]}" "mkdir -p $r";tar -C "$repo/sim/matched_dual_actor" -cf - model.py terminal.py | "${ssh[@]}" "cd $r; tar --no-same-owner -xf -"
role=${1:-fit}
if [[ "$role" = fit ]];then
  test -s "$src/source.npz"
  if test ! -s "$out/weights_lock.json";then
    tmp=$(mktemp -p "$out" --suffix=.tar)
    tar -C "$src" -cf - source.npz -C "$h/matched_dual_actor/models" fixed_11.pt | "${ssh[@]}" "cd $r; export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; python terminal.py fit --device cpu" > "$tmp"
    tar --no-same-owner -C "$out" -xf "$tmp"
    /usr/bin/python3 - "$out" <<'PY'
from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1]);d=json.loads((p/'weights_lock.json').read_text())
for name,sha in d['clock_weights'].items():assert hashlib.sha256((p/(name+'.pt')).read_bytes()).hexdigest()==sha
PY
  fi
elif [[ "$role" = score ]];then
  test -s "$out/weights_lock.json";test -s "$obs/observed.npz"
  if test ! -s "$out/decision_lock.json";then
    tmp=$(mktemp -p "$out" --suffix=.tar)
    tar -C "$out" -cf - observer_direct.pt observer_turn.pt readout_direct.pt readout_turn.pt observer_direct_final100.pt observer_turn_final100.pt readout_direct_final100.pt readout_turn_final100.pt -C "$obs" observed.npz | "${ssh[@]}" "cd $r; export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; python terminal.py score --device cpu" > "$tmp"
    tar -C "$out" --no-same-owner -xf "$tmp"
  fi
else exit 2; fi
