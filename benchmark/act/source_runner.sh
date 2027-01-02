#!/usr/bin/env bash
set -euo pipefail
cd /workspace/standard_act
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p=/opt/standard-act/bin/python
until test -e data.ready; do test ! -e drain || exit 0; sleep 4; done
if ! test -s profiles/budgets.json; then "$p" -u code/fit.py profile >logs/profile.log 2>&1; fi
for s in $("$p" -c "import json;print(*json.load(open('profiles/budgets.json'))['checkpoints'])"); do
  for m in native native_return geometry_return; do
    test ! -e drain || exit 0
    if ! test -s models/${m}_${s}_bc.json; then "$p" -u code/fit.py train --arm "$m" --steps "$s" >"logs/train_${m}_$s.log" 2>&1; fi
    test -s models/${m}_${s}_bc.json || exit 0
  done
  touch profiles/fit_${s}.ready
  until test -s "profiles/source_${s}.ready"; do test ! -e drain || exit 0; sleep 5; done
done
touch profiles/source_fit_all.ready
