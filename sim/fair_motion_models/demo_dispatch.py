"""Replay trained weights only after a complete matched source family has been mirrored."""
import hashlib,json,subprocess,time
from pathlib import Path
import numpy as np
from mirror import BASE,REMOTE,write

H=BASE/'demonstrations';S=Path(__file__).parent.resolve();REMOTE_DIR='/tmp/fair_motion_models'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def seal(p,item):
    blob=(json.dumps(item,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==blob
    else:write(p,blob)


def send(job,blob):job.stdin.write(len(blob).to_bytes(8,'little'));job.stdin.write(blob);job.stdin.flush()


def receive(job,name):
    hdr=job.stdout.readline()
    if not hdr:raise RuntimeError('Worker failed before '+name)
    meta=json.loads(hdr);assert meta['name']==name and 0<meta['length']<10_000_000;blob=job.stdout.read(meta['length']);assert hashlib.sha256(blob).hexdigest()==meta['sha']
    p=H/name
    if p.exists():assert p.read_bytes()==blob
    else:write(p,blob)
    job.stdin.write((meta['sha']+'\n').encode());job.stdin.flush()


def run(family):
    folder=BASE/'models' if family=='compact' else BASE/family/'models';modes=('fixed','direct','turn','conventional') if family=='compact'else('magnitude','magnitude_stop')
    while not all((folder/f'family_{s}_9600.json').exists()for s in (11,22,33)):time.sleep(15)
    rows=[];paths=[]
    for n in (9600,2400,600):
        for s in (11,22,33):
            for m in modes:
                tag=f'{m}_{s}_{n}';p=folder/(tag+'.pt');row=dict(name=tag,sha=sha(p),receipt=sha(p.with_suffix('.json')),family=family)
                rows.append(row)
                if not(H/(tag+'.json')).exists():paths.append(p)
    seal(H/(family+'_lock.json'),dict(weights=rows,protocol=sha(H/'protocol.json'),source_code={k:sha(S/k)for k in ('demo_metrics.py','demo_remote.py','demo_dispatch.py')}))
    todo=[r for r in rows if not(H/(r['name']+'.json')).exists()]
    if todo:
        from contact_dispatch import reserve
        reserve()
        with (H/(family+'.log')).open('ab',buffering=0)as log,subprocess.Popen(REMOTE+[f'cd {REMOTE_DIR} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u demo_remote.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as job:
            send(job,json.dumps(todo).encode());receive(job,'roster.json')
            for r,p in zip(todo,paths):send(job,p.read_bytes());receive(job,r['name']+'.json')
            assert job.wait()==0
    paths=[H/(r['name']+'.json')for r in rows];seal(H/(family+'_complete.json'),dict(lock=sha(H/(family+'_lock.json')),roster=sha(H/'roster.json'),results={p.name:sha(p)for p in paths}))


def main():
    H.mkdir(exist_ok=True);write(H/'protocol.json',(S/'demo_protocol.json').read_bytes())
    for n in ('demo_metrics.py','demo_remote.py'):
        subprocess.run(REMOTE+[f'cat > {REMOTE_DIR}/{n}'],input=(S/n).read_bytes(),check=True)
    for k in ('compact','curvature'):run(k)

if __name__=='__main__':main()
