#!/usr/bin/env bash
set -euo pipefail
cd /workspace/encoder_ablation/recovery_replication
w=$PWD
export ACQUISITION_ROOT="$w/inputs" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg
sim=/workspace/sim/venv/bin/python
export PYTHONPATH="$w/inputs/code:/workspace/sim:$w/../recovery_credit/code:$w/../token_recall/code"
python - <<'PY'
import hashlib,json,time
from pathlib import Path
r=Path('.');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads((r/'protocol.json').read_text())
assert sha(r/'code/simulate.py')==p['simulator'] and sha(r/'code/infer.py')==p['inference']
assert all(sha(r/'inputs'/k)==v for k,v in p['sources'].items())
if (r/'registered.json').exists():
    assert json.loads((r/'registered.json').read_text())['protocol']==sha(r/'protocol.json')
else:
    assert len(list((r/'prefix').glob('*.npz')))==len(list((r/'branches').glob('*.npz')))==0
    (r/'registered.json').write_text(json.dumps(dict(protocol=sha(r/'protocol.json'),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),prior_episode_count=0))+'\n')
PY
batch(){
 local stage=$1 n=$2 pids=()
 for ((s=0;s<n;s++));do
   "$sim" -u code/simulate.py "$w" "$stage" "$s" "$n" >"logs/${stage}_${s}.log" 2>&1 &
   pids+=($!)
 done
 for p in "${pids[@]}";do wait "$p";done
}
[[ $(find prefix -name '*.npz' | wc -l) == 90 ]] || batch prefix 4
[[ -s choice_lock.json ]] || python -u code/infer.py "$w" lock >logs/infer.log 2>&1
[[ $(find branches -name '*.npz' | wc -l) == 180 ]] || batch branches 4
python -u code/infer.py "$w" serve >logs/service.log 2>&1 &
service=$!
trap 'kill "$service" 2>/dev/null || true' EXIT
until [[ -s service.ready ]];do kill -0 "$service";sleep 2;done
batch live 2
python - <<'PY'
from multiprocessing.connection import Client
with Client(('127.0.0.1',23056),authkey=b'physical-recovery-replication') as c:c.send('stop');assert c.recv()=='stopped'
PY
wait "$service"
touch native.complete
