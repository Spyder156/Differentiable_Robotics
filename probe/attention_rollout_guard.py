"""Continuously escrow blinded endpoints, verify source SHA and retire only the registered native allocation."""
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from attention_rollout_close import STAGES,FORKS,HOST,ROOT,finalize,retire
from attention_rollout_escrow import SEALED,copy as escrow,unseal,ALLOWED
from attention_rollout_mirror import copy
from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import open_allowed,put,fork_release
from attention_rollout_watch import watch


CUTOFF=datetime(2026,12,31,19,35,tzinfo=timezone.utc).timestamp()
FINAL=datetime(2026,12,31,19,55,tzinfo=timezone.utc).timestamp()


def allowed(stage):
    return stage not in ALLOWED or open_allowed(stage if stage in ('test','disturbed') else 'test')


def status():
    cmd=ROOT+'for p in *.complete; do test -e "$p" && echo "$p"; done'
    return {x.removesuffix('.complete') for x in subprocess.check_output(HOST+[cmd],text=True,timeout=45).splitlines() if x}


def opaque_backups(done):
    for s in STAGES:
        if s in done and not allowed(s) and not (SEALED/s/'verified.json').exists():
            info=escrow(s)
            print('Encrypted native evidence',s,info['sealed'],flush=True)


def verify_presence(complete):
    out={}
    manifest=subprocess.check_output(HOST+[ROOT+"find outputs exposed -type f -name '*.npz' -print0 | sort -z | xargs -0 -r sha256sum"],text=True,timeout=900)
    for line in manifest.splitlines():
        h,path=line.split(None,1)
        cls,stage,name=Path(path).parts
        dest=NATIVE/'raw'/stage/name if cls=='outputs' else NATIVE/'forks'/stage/'exposed'/name
        if dest.is_file():
            assert digest(dest.read_bytes())==h,path
            out[path]=dict(physical_sha256=h,storage='native_record')
        else:
            proof=SEALED/stage/'verified.json'
            if not proof.is_file():
                possible=sorted((SEALED/stage).glob('partial_*.json'),key=lambda p:int(p.stem.split('_')[1]))
                proof=possible[-1] if possible else proof
            row=json.loads(proof.read_text())['files'][name]
            assert row['physical_sha256']==h
            assert digest((SEALED/stage/(name+'.cms')).read_bytes())==row['ciphertext_sha256']
            out[path]=dict(**row,storage='authorized_opaque_escrow')
    if complete:
        expected=sum(len(json.loads((NATIVE/'manifests'/(s+'.json')).read_text())['jobs']) for s in STAGES)
        assert sum(p.startswith('outputs/') for p in out)==expected
        assert sum(p.startswith('exposed/') for p in out)==316
    return out


def snapshot(done,complete=True):
    for stage in STAGES:
        if stage in FORKS:
            copy('exposed/'+stage,NATIVE/'forks'/stage/'exposed')
        if allowed(stage):
            copy('outputs/'+stage,NATIVE/'raw'/stage)
        elif stage not in done:
            escrow(stage,partial=True)
    if complete:
        cmd=ROOT+'source code/attention_rollout_env.sh; if [[ ! -s latency.json ]]; then "$py" code/attention_rollout_cost.py --root "$PWD"; fi; cat latency.json'
        latency=json.loads(subprocess.check_output(HOST+[cmd],text=True,timeout=300))
        put(NATIVE/'latency.json',latency)
    subprocess.run(['bash','probe/attention_rollout_archive.sh'],check=True,timeout=600)
    data=verify_presence(complete)
    put(NATIVE/'native_storage_sha256.json',data)
    pending=[s for s in STAGES if s in ALLOWED and not allowed(s)]
    put(NATIVE/'preserved.json',dict(complete_physical_enrollment=complete,completed_stages=sorted(done),pending_decision_releases=pending,
            native_outputs=sum(k.startswith('outputs/')for k in data),exposed=sum(k.startswith('exposed/')for k in data),
            native_digest_index=digest((NATIVE/'native_storage_sha256.json').read_bytes()),
            public_source=digest((NATIVE/'producer/sha256.txt').read_bytes())))
    return pending


def close_from_escrow():
    original=json.loads((NATIVE/'worker/native_worker.json').read_text())['pod']
    assert original['id']=='cc0swpg8q69rgj' and original['name']=='aktok-attention-native-20261231'
    assert (NATIVE/'preserved.json').is_file()
    (NATIVE/'stop_mirror').touch()
    subprocess.run([sys.executable,'probe/attention_rollout_worker.py','retire'],check=True)
    absent=json.loads((NATIVE/'worker/worker_retired.json').read_text())
    assert absent['id']==original['id']
    put(NATIVE/'closed.json',dict(worker=original['id'],verified_storage=digest((NATIVE/'preserved.json').read_bytes()),
        absence=absent,publication='Any embargoed scientific outcomes remain encrypted until authorized local release.'))


def offline():
    # Scientific grading can finish locally even after the cloud worker has been destroyed.
    from attention_rollout_figure import figure
    from attention_rollout_reader import main as build_reader
    for s in ALLOWED:
        if (SEALED/s/'verified.json').exists() and allowed(s):
            unseal(s)
    for s in FORKS:
        if allowed(s) and not (NATIVE/'forks'/s/'verified.json').exists():
            expected=len(json.loads((NATIVE/'manifests'/(s+'.json')).read_text())['jobs'])
            if len(list((NATIVE/'raw'/s).glob('*.npz')))==expected:fork_release(s)
    if not watch():return False
    original=json.loads((NATIVE/'native_storage_sha256.json').read_text())
    for path,record in original.items():
        cls,s,n=Path(path).parts
        file=NATIVE/'raw'/s/n if cls=='outputs' else NATIVE/'forks'/s/'exposed'/n
        assert digest(file.read_bytes())==record['physical_sha256']
    put(NATIVE/'native_sha256.json',{k:v['physical_sha256'] for k,v in original.items()})
    page=build_reader();figure()
    put(NATIVE/'verified.json',dict(physical_trajectories=sum(k.startswith('outputs/') for k in original),
         by_stage={s:sum(k.startswith('outputs/'+s+'/') for k in original) for s in STAGES},matches=len(original),
         exposed=sum(k.startswith('exposed/')for k in original),native_manifest=digest((NATIVE/'native_sha256.json').read_bytes()),
         reader=str(page.relative_to(NATIVE)),reader_sha=digest(page.read_bytes()),archive_verified_after_independent_release=True,
         complete_storage_receipt=digest((NATIVE/'preserved.json').read_bytes())))
    return True


def stop_owned_trial_engines():
    # Verify exact node receipt before stopping only this study's independent queues/engines.
    pod=json.loads((NATIVE/'worker/native_worker.json').read_text())['pod']
    assert pod['id']=='cc0swpg8q69rgj' and pod['name']=='aktok-attention-native-20261231'
    stop=r"""set -eu
cd /workspace/attention_native
python - <<'PY_STOP'
import os, signal
from pathlib import Path
root=Path('/workspace/attention_native')
entry={'code/attention_rollout_batch.sh','code/attention_rollout_queue.sh','code/attention_source_lanes.sh',
       'code/rolling_queue.sh','code/learned_queue.sh','code/attention_rollout_native.py',
       'code/attention_rollout_secondary.py','code/attention_rollout_learned.py'}
for d in Path('/proc').glob('[0-9]*'):
    try:
        if (d/'cwd').resolve()!=root: continue
        argv=(d/'cmdline').read_bytes().decode().strip('\0').split('\0')
        if not any(x in entry for x in argv): continue
        os.kill(int(d.name),signal.SIGTERM)
    except (ProcessLookupError,FileNotFoundError,PermissionError):pass
PY_STOP
sleep 2
"""
    subprocess.run(HOST+[stop],check=True,timeout=40)


def deadline():
    if (NATIVE/'closed.json').is_file() or (NATIVE/'worker/worker_retired.json').is_file():return
    stop_owned_trial_engines()
    done=status()
    opaque_backups(done)
    snapshot(done,complete=set(STAGES)<=done)
    close_from_escrow()

def main():
    mutex=(NATIVE/'guard.lock').open('a')
    fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (NATIVE/'closed.json').exists():
        while True:
            done=status()
            opaque_backups(done)
            now=time.time()
            if set(STAGES)<=done:
                if all(allowed(s) for s in STAGES):
                    if watch():
                        finalize();retire();return
                else:
                    pending=snapshot(done)
                    print('HDD verified; pending blinded release only',pending,flush=True)
                    close_from_escrow()
                    break
            if now>=CUTOFF:
                # Stop only trial processes on this dedicated machine at a scientific file boundary.
                # Each full episode is atomically renamed; interrupted temporary data is never counted.
                stop_owned_trial_engines()
                done=status()
                snapshot(done,complete=False);close_from_escrow();return
            time.sleep(25)
    if (NATIVE/'verified.json').exists():return
    if (NATIVE/'preserved.json').is_file() and json.loads((NATIVE/'preserved.json').read_text())['complete_physical_enrollment']:
        while not offline():time.sleep(45)


if __name__=='__main__':
    if '--deadline' in sys.argv:deadline()
    else:main()
