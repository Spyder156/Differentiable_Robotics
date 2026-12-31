"""Finish only this attention-native worker after all enrolled records are verified on HDD."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import put
from attention_rollout_reader import main as build_reader
from attention_rollout_figure import figure

ROOT='cd /workspace/attention_native; '
HOST=['bash','probe/attention_rollout_host.sh']
FORKS=('fit','validation','test','disturbed')
STAGES=('sentinel','sentinel_repeat','stock','whole_11','repeat_22','repeat_33','budget','live','rolling','learned',*FORKS)


def local_path(remote):
    parts=Path(remote).parts
    if parts[0]=='outputs':
        return NATIVE/'raw'/parts[1]/parts[2]
    if parts[0]=='exposed':
        return NATIVE/'forks'/parts[1]/'exposed'/parts[2]
    raise ValueError(remote)


def ready():
    proofs=[NATIVE/'forks'/s/'sensor_replay.json' for s in FORKS]
    proofs += [NATIVE/'scores'/s/'verified.json' for s in STAGES if s not in (*FORKS,'sentinel','sentinel_repeat')]
    proofs += [NATIVE/'scores'/s/'calendar_audit.json' for s in ('live','rolling','learned')]
    proofs += [NATIVE/'scores/secondary_contrasts.json',NATIVE/'scores/contrasts.json',NATIVE/'forks/disturbed/pulse_audit.json',
               NATIVE/'sentinel_same_device.json',NATIVE/'selector_runtime_verified.json',NATIVE/'rolling_deployment.json',NATIVE/'learned_deployment.json']
    return proofs


def finalize():
    pending=[p for p in ready() if not p.exists()]
    if pending:raise SystemExit('Unfinished archives: '+', '.join(str(x.relative_to(NATIVE)) for x in pending))
    status=subprocess.check_output(HOST+[ROOT+'ls *.complete'],text=True).splitlines()
    if set(STAGES)!={s.removesuffix('.complete') for s in status}:
        raise ValueError('Remote completion markers differ from enrollment')
    costs=subprocess.check_output(HOST+[ROOT+'set -eu; source code/attention_rollout_env.sh; if [[ ! -s latency.json ]]; then "$py" code/attention_rollout_cost.py --root "$PWD"; fi; cat latency.json'],text=True)
    put(NATIVE/'latency.json',json.loads(costs))
    subprocess.run(['bash','probe/attention_rollout_archive.sh'],check=True)
    report=subprocess.check_output(HOST+[ROOT+"find outputs exposed -type f -name '*.npz' -print0 | sort -z | xargs -0 sha256sum"],text=True)
    verified={}
    for line in report.splitlines():
        sha,name=line.split(None,1);path=local_path(name)
        if digest(path.read_bytes())!=sha:raise ValueError('Archive mismatch '+name)
        verified[name]=sha
    counts={g:len(json.loads((NATIVE/'manifests'/(g+'.json')).read_text())['jobs']) for g in STAGES}
    if sum(k.startswith('outputs/') for k in verified)!=sum(counts.values()):raise ValueError('Physical enrollment count mismatch')
    if sum(k.startswith('exposed/') for k in verified)!=sum(counts[s]//3 for s in FORKS):raise ValueError('Sensor enrollment mismatch')
    put(NATIVE/'native_sha256.json',verified)
    page=build_reader()
    figure()
    meta=dict(physical_trajectories=sum(counts.values()),by_stage=counts,matches=len(verified),
              exposed=sum(counts[s]//3 for s in FORKS),native_manifest=digest((NATIVE/'native_sha256.json').read_bytes()),
              proofs={str(p.relative_to(NATIVE)):digest(p.read_bytes()) for p in ready()},
              reader=str(page.relative_to(NATIVE)),reader_sha=digest(page.read_bytes()),
              code=digest((NATIVE/'producer/sha256.txt').read_bytes()),cost=digest((NATIVE/'latency.json').read_bytes()))
    put(NATIVE/'verified.json',meta)
    return meta


def retire():
    verified=NATIVE/'verified.json'
    if not verified.is_file():raise RuntimeError('The physical archive is pending')
    record=json.loads(verified.read_text());manifest=NATIVE/'native_sha256.json'
    assert digest(manifest.read_bytes())==record['native_manifest']
    assert all(digest((NATIVE/k).read_bytes())==v for k,v in record['proofs'].items())
    receipt=json.loads((NATIVE/'worker/native_worker.json').read_text())['pod']
    assert receipt['name']=='aktok-attention-native-20261231' and receipt['id']!='irm18g4r43vnmm'
    (NATIVE/'stop_mirror').touch()
    subprocess.run(['python','probe/attention_rollout_worker.py','retire'],check=True)
    proof=json.loads((NATIVE/'worker/worker_retired.json').read_text());assert proof['id']==receipt['id']
    put(NATIVE/'closed.json',dict(worker=receipt['id'],verified=digest(verified.read_bytes()),absence=proof))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('operation',choices=['verify','retire'])
    if p.parse_args().operation=='verify':print(finalize())
    else:retire()
