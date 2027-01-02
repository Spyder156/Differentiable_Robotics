#!/usr/bin/env bash
set -euo pipefail
cd /workspace/stock_act_pair
python - <<'PY'
from pathlib import Path
s=Path('code/sim_server.py').read_text();anchor='    elif m["cmd"] == "step":'
assert s.count(anchor)==1
Path('code/native_server.py').write_text(s.replace(anchor,'    elif m["cmd"] == "act_goal":\n        send(conn, [bool(env.env._eval_predicate(x)) for x in env.env.parsed_problem["goal_state"]])\n'+anchor))
PY
for i in 0 1 2 3; do
  (OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /opt/stock-actor/bin/python -u code/native.py "$PWD" "$i" 4 >"logs/native$i.log" 2>&1)&
done
wait
