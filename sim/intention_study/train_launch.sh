#!/usr/bin/env bash
set -euo pipefail
host=(bash sim/intention_study/host.sh)
r=/workspace/intention_study
tar -cf - -C sim/intention_study model.py train.py train_protocol.json | "${host[@]}" "tar --no-same-owner -xf - -C $r/code"
"${host[@]}" "cd $r; (nohup bash -c 'set -e; until test -e features.ready.json; do sleep 4; done; /opt/intention-actor/bin/python -u code/train.py --phase primary; /opt/intention-actor/bin/python -u code/train.py --phase weighting' >logs/train.log 2>&1 </dev/null &)"
