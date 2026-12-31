"""Transfer only the separately source-locked rolling readouts and start the queued physical pair."""
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time
from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import put


def main():
    src=Path(__file__).parent
    selector=NATIVE.parent/'selector'
    weights=selector/'time_models/weights.npz'
    lineage=weights.parent/'lineage.json'
    lock=weights.parent/'model_lock.json'
    while not (lineage.exists() and (NATIVE/'selector_runtime_verified.json').exists()):
        time.sleep(10)
    assert json.loads(lock.read_text())['sha256']==digest(weights.read_bytes())
    assert json.loads(lineage.read_text())['models']==digest(lock.read_bytes())
    stage={'code/'+n:src/'attention_selector'/n for n in ('common_runtime.py','runtime.py','features.py','time_basis.py')}
    stage.update({'code/attention_rollout_secondary.py':src/'attention_rollout_secondary.py',
                  'manifests/rolling.json':NATIVE/'manifests/rolling.json',
                  'selector/time_weights.npz':weights,'selector/time_model_lock.json':lock})
    values={k:digest(v.read_bytes()) for k,v in stage.items()}
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as tar:
        for remote,local in stage.items():
            tar.add(local,arcname=remote)
    host=['bash','probe/attention_rollout_host.sh']
    subprocess.run(host+['cd /workspace/attention_native; tar --no-same-owner -xzf -'],input=buf.getvalue(),check=True)
    remote=subprocess.check_output(host+['cd /workspace/attention_native; sha256sum '+' '.join(stage)],text=True)
    assert dict((p,h) for h,p in map(str.split,remote.splitlines()))==values
    put(NATIVE/'rolling_deployment.json',dict(files=values,lineage=digest(lineage.read_bytes())))
    script="""set -euo pipefail
cd /workspace/attention_native
source code/attention_rollout_env.sh
exec 8>rolling.lock
flock -n 8 || exit 0
until [[ -f live.complete ]] && [[ -f budget.complete ]]; do sleep 10; done
for round in 1 2 3; do
  pids=(); rc=0
  for ((i=0;i<3;i++)); do "$py" -u code/attention_rollout_secondary.py --root "$PWD" --jobs manifests/rolling.json --width 3 --index "$i" --port 28210 >"rolling.$i.log" 2>&1 & pids+=("$!"); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  if [[ $rc == 0 ]]; then touch rolling.complete; exit 0; fi
done
exit 1
"""
    subprocess.run(host+['cd /workspace/attention_native; cat >code/rolling_queue.sh'],input=script.encode(),check=True)
    subprocess.run(host+['cd /workspace/attention_native; nohup bash code/rolling_queue.sh >rolling.log 2>&1 </dev/null &'],check=True)


if __name__=='__main__':
    main()
