"""Close just the two assigned temporary pods once each consumer has a verified HDD copy."""
import argparse,datetime,hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation')
MOTOR=ROOT/'attention_motor';EXPERT=ROOT/'attention_expert'
UTC=datetime.timezone.utc
DEADLINE=datetime.datetime(2026,12,31,19,54,tzinfo=UTC)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mini_ready():
    d=MOTOR/'internal';p=d/'native_scores.json'
    if not ((ROOT/'attention_inertia/independent_archive.complete').exists() and (d/'fits/complete').exists() and p.is_file()):return False
    info=read(p)
    return info['count']==416 and len(info['raw_sha256'])==416 and all(sha(d/name)==v for name,v in info['raw_sha256'].items())
def expert_ready():
    credit=MOTOR/'attention_credit'
    if not ((EXPERT/'independent_archive.complete').exists() and (EXPERT/'fit_inputs.sha256').is_file()):return False
    if (EXPERT/'worker/credit_released.json').is_file():return True
    if not all((credit/f).is_file() for f in ('training.json','held_lock.json','history_lock.json','results.json','history_results.json')):return False
    train=read(credit/'training.json');held=read(credit/'held_lock.json');result=read(credit/'results.json')
    return (len(train['models'])==12 and all(sha(credit/'fit'/(name+'.pt'))==v['sha256'] for name,v in train['models'].items())
            and len(held['all_ids'])==88 and held['training_sha']==sha(credit/'training.json') and result['lock_sha']==sha(credit/'held_lock.json'))
def main():
    p=argparse.ArgumentParser();p.add_argument('role',choices=('mini','expert'));role=p.parse_args().role
    folder=(MOTOR if role=='mini' else EXPERT)/'worker'
    pod={'mini':'d0gahenyy1sj4u','expert':'mvapaeiq8v5xce'}[role]
    assert read(folder/'native_worker.json')['pod']['id']==pod
    while True:
        if (folder/'worker_retired.json').exists():return
        try:ready=(mini_ready if role=='mini' else expert_ready)()
        except (OSError,ValueError,KeyError):ready=False
        now=datetime.datetime.now(UTC)
        if ready or now>=DEADLINE:break
        time.sleep(20)
    reason='all study and consumer evidence verified' if ready else 'hard six-hour reservation; last mirrored work retained'
    evidence={'id':pod,'reason':reason,'time':now.isoformat(),'role':role}
    if role=='expert' and not ready:
        # Keep the scoped CPU consumer's source weights and locks if it was interrupted.
        dest=EXPERT/'consumer_checkpoint';dest.mkdir(exist_ok=True)
        command=['bash','sim/attention_expert/host.sh','cd /workspace/attention_credit && if test -d out; then tar -cf - out; else tar -cf - --files-from /dev/null; fi']
        with (dest/'out.tar').open('wb') as out:
            try:evidence['consumer_archive_status']=subprocess.run(command,stdout=out,timeout=90).returncode
            except subprocess.TimeoutExpired:evidence['consumer_archive_status']='timeout'
    (folder/'close_authorization.json').write_text(json.dumps(evidence,indent=2)+'\n')
    script='probe/attention_motor_worker.py' if role=='mini' else 'sim/attention_expert/worker.py'
    for _ in range(8):
        ret=subprocess.run(['python3',script,'retire']).returncode
        if ret==0 and read(folder/'worker_retired.json')['id']==pod:print('Verified retired',pod,flush=True);return
        time.sleep(15)
    raise RuntimeError('Retirement requires owner attention')
if __name__=='__main__':main()
