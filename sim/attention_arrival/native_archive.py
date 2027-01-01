"""Incrementally mirror native outcomes and verify producer digests, keeping held outcomes sealed."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

H = Path('/media/raghav/HardDrive1/ActionTokenisation')
N = H/'attention_arrival/native'
A = H/'attention_resume_20270101'
REMOTE = '/workspace/attention_arrival'
SPLITS = ('fit', 'validation', 'test')


def digest(path):
    obj = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1048576), b''):
            obj.update(chunk)
    return obj.hexdigest()


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(record, sort_keys=True, indent=2)+'\n').encode()
    if path.exists() and path.read_bytes() == payload:
        return
    tmp = path.with_name(path.name + '.' + str(os.getpid())+'.part')
    tmp.write_bytes(payload)
    tmp.replace(path)


def rows(spec, split):
    return [c for group in spec['groups'] if group['split'] == split for c in group['cases']]


def sync():
    host,port = (A/'address').read_text().split()
    opts = ['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=10','-o','StrictHostKeyChecking=yes','-o',f'UserKnownHostsFile={A}/known_hosts','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key'),'-p',port]
    paths = [('outputs/fit','raw/fit'), ('outputs/validation','raw/validation'), ('sealed/test','sealed/test')]
    for split in SPLITS:
        paths += [(f'exposed/{split}',f'forks/{split}/exposed'),(f'hashes/{split}',f'hashes/{split}')]
    def copy(pair):
        src, dest = pair
        folder = N/dest
        folder.mkdir(exist_ok=True,parents=True)
        result=subprocess.run(['rsync','-rt','--ignore-existing','--exclude=*.part*','--timeout=45','-e',shlex.join(opts),f'root@{host}:{REMOTE}/{src}/',str(folder)+'/'],capture_output=True,text=True)
        if result.returncode and 'No such file or directory' not in result.stderr:
            print(src,result.stderr[-400:],flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(copy,paths))


def finalize(spec):
    expected={}
    for split in SPLITS:
        for c in rows(spec,split):
            for arm in spec['arms'][split]:
                stem=f"{c['id']}__{arm}"
                receipt=N/'hashes'/split/(stem+'.json')
                path=N/'sealed/test'/(stem+'.npz.cms') if split=='test' else N/'raw'/split/(stem+'.npz')
                if not receipt.exists() or not path.exists():return False
                expected[(split,stem)]=(receipt,path)
    for split in SPLITS:
        if any(not (N/'forks'/split/'exposed'/(c['id']+'.npz')).exists() for c in rows(spec,split)):return False
    result=subprocess.run(['bash','sim/attention_resume/host.sh',"cd /workspace/attention_arrival && test -f native.complete && test -f seals.complete && find exposed -type f -name '*.npz' -print0 | sort -z | xargs -0 -r sha256sum"],capture_output=True,text=True)
    if result.returncode or not result.stdout.strip():return False
    remote={k:v for v,k in [line.split('  ',1) for line in result.stdout.splitlines()]}
    files={}
    for split in SPLITS:
        for c in rows(spec,split):
            name=c['id']+'.npz';path=N/'forks'/split/'exposed'/name;sha=digest(path)
            assert sha==remote[f'exposed/{split}/{name}'],path
            files[str(path.relative_to(N))]=sha
    assert len(remote)==len(files)==426
    for (split,stem),(receipt,path) in expected.items():
        meta=json.loads(receipt.read_text());sha=digest(path)
        assert sha==meta['cipher_sha256' if split=='test' else 'raw_sha256'],path
        if split!='test':assert path.stat().st_size==meta['bytes']
        files[str(path.relative_to(N))]=sha
        files[str(receipt.relative_to(N))]=digest(receipt)
    totals={s:len(rows(spec,s))*len(spec['arms'][s]) for s in SPLITS}
    assert len(expected)==1770 and totals=={'fit':1152,'validation':288,'test':330}
    save(N/'archive_manifest.json',files)
    worker=json.loads((A/'receipt.json').read_text())
    record=dict(worker=worker['id'],worker_receipt_sha256=digest(A/'receipt.json'),physical_trajectories=1770,physical=1770,by_split=totals,exposed=426,sealed_held=330,manifest_sha256=digest(N/'archive_manifest.json'),deployment_sha256=digest(N/'deployment.json'),simulation_complete=True,all_producer_digests_matched=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    save(N/'verified_storage.json',record);save(A/'arrival.archived.json',record)
    return True



def progress():
    by_split={s:dict(receipts=len(list((N/'hashes'/s).glob('*.json'))),sensors=len(list((N/'forks'/s/'exposed').glob('*.npz'))),paired_checks=len(list((N/'forks'/s/'checked').glob('*.json')))) for s in SPLITS}
    n=sum(v['receipts'] for v in by_split.values());now=time.time();p=N/'acquisition_progress.json'
    previous=json.loads(p.read_text()) if p.is_file() else {};samples=previous.get('samples',[])
    if not samples or now-samples[-1][0]>=55:samples.append([now,n])
    active=[(t,k) for t,k in samples if k>0 and now-t<=15*60]
    rate=None if len(active)<2 else 60*(n-active[0][1])/max(1,now-active[0][0])
    save(p,dict(worker=json.loads((A/'receipt.json').read_text())['id'],physical_hdd_receipts=n,expected=1770,by_split=by_split,rolling_15min_per_minute=rate,rolling_eta_utc=None if not rate else time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(now+60*(1770-n)/rate)),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(now)),samples=samples))

def main():
    spec=json.loads((N/'deployment.json').read_text())
    while not (A/'arrival.archived.json').exists():
        if (A/'address').exists() and (A/'known_hosts').exists():
            sync()
            progress()
            if finalize(spec):break
        time.sleep(12)

if __name__=='__main__':main()
