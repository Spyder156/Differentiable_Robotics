"""Register the held native return-trained temporal mixer and physically execute both locked arms."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time
from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import put

SRC=Path(__file__).resolve().parent
MANIFEST=NATIVE/'manifests/learned.json'


def register():
    base=NATIVE/'protocol.json';p=json.loads(base.read_text())
    jobs=[dict(case=c,arm=a,model='two_11',depth=1,cadence=10) for c in p['live'] for a in ['creditturn_refresh','creditstate_refresh']]
    parent=json.loads((NATIVE/'runtime_lock.json').read_text())['parent']
    put(MANIFEST,dict(group='learned',stage='live_secondary',jobs=jobs,model_sha={'two_11':parent},
        protocol=digest(base.read_bytes()),producer=digest((SRC/'attention_rollout_learned.py').read_bytes()),
        base_driver=digest((SRC/'attention_rollout_native.py').read_bytes()),sensors=digest((SRC/'attention_rollout_secondary.py').read_bytes()),
        specification='Frozen three-seed learned temporal model; consume five true stereo observations sampled from nine native ticks, q/previous command, actual held plan and official goal-conditioned encoder. Identical inputs, parameter budgets and opportunity costs for direct-state versus signed tangent-change readouts. Source-only 25% prices; fixed10, one fresh call per complete40.'))


def stage():
    credit=NATIVE.parent/'attention_credit';receipt=credit/'training.json'
    while not (credit/'held_lock.json').exists() or not (NATIVE/'selector_runtime_verified.json').exists():
        time.sleep(10)
    authority=json.loads(receipt.read_text())
    files={'code/attention_credit_live.py':SRC.parent/'sim/attention_credit/live.py',
           'code/mixer.py':SRC.parent/'sim/attention_credit/mixer.py','code/attention_rollout_learned.py':SRC/'attention_rollout_learned.py',
           'code/attention_rollout_secondary.py':SRC/'attention_rollout_secondary.py',
           'credit/training.json':receipt,'credit/held_lock.json':credit/'held_lock.json','manifests/learned.json':MANIFEST}
    for method in ('trained_turn','trained_state'):
        for seed in (11,22,33):
            key=f'{method}_{seed}';f=credit/'fit'/(key+'.pt')
            assert digest(f.read_bytes())==authority['models'][key]['sha256']
            files['credit/fit/'+f.name]=f
    vals={k:digest(v.read_bytes()) for k,v in files.items()};buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as tar:
        for k,v in files.items():tar.add(v,arcname=k)
    host=['bash',str(SRC/'attention_rollout_host.sh')]
    subprocess.run(host+['cd /workspace/attention_native; mkdir -p credit/fit; tar --no-same-owner -xzf -'],input=buf.getvalue(),check=True)
    remote=subprocess.check_output(host+['cd /workspace/attention_native; sha256sum '+' '.join(files)],text=True)
    assert dict((p,h) for h,p in map(str.split,remote.splitlines()))==vals
    put(NATIVE/'learned_deployment.json',dict(files=vals,held_lock=vals['credit/held_lock.json']))
    script="""set -euo pipefail
cd /workspace/attention_native
source code/attention_rollout_env.sh
exec 8>learned.lock
flock -n 8 || exit 0
until [[ -f rolling.complete ]] && [[ -f disturbed.complete ]]; do sleep 10; done
for round in 1 2 3; do
 pids=(); rc=0
 for ((i=0;i<4;i++)); do "$py" -u code/attention_rollout_learned.py --root "$PWD" --jobs manifests/learned.json --width 4 --index "$i" --port 28250 >"learned.$i.log" 2>&1 & pids+=("$!"); done
 for p in "${pids[@]}"; do wait "$p" || rc=1; done
 if [[ $rc == 0 ]]; then touch learned.complete; exit 0; fi
done
exit 1
"""
    subprocess.run(host+['cd /workspace/attention_native; cat >code/learned_queue.sh'],input=script.encode(),check=True)
    subprocess.run(host+['cd /workspace/attention_native; nohup bash code/learned_queue.sh >learned.log 2>&1 </dev/null &'],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('operation',choices=['register','stage'])
    if p.parse_args().operation=='register':register()
    else:stage()
