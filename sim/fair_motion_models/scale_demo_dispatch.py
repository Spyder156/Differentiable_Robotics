"""Seal and evaluate full-width and compact capacity siblings on the identical source-excluded instructions."""
import hashlib,json,subprocess,time
from pathlib import Path
from mirror import BASE,REMOTE,write
from optional import optional_lane
from contact_dispatch import send,recv,sha

S=Path(__file__).parent;D=BASE/'demonstrations/scale';REMOTE_DIR='/tmp/fair_motion_models'


def main():
    D.mkdir(exist_ok=True,parents=True)
    for n in ('scale_demo_remote.py','bridge.py','demo_remote.py','demo_metrics.py','contact_extract.py'):
        subprocess.run(REMOTE+[f'cat > {REMOTE_DIR}/{n}'],input=(S/n).read_bytes(),check=True)
    expected={(f,m,s)for f in ('intact','bridge')for s in (11,22,33)for m in ('fixed','direct','turn')}
    while expected:
        for family,mode,seed in sorted(expected.copy(),key=lambda x:(x[2],x[0],x[1])):
            target=D/f'{family}_{mode}_{seed}_2400.json';folder=BASE/family/'models';ck=folder/f'{mode}_{seed}_2400.pt';receipt=folder/f'family_{seed}_2400.json'
            if target.exists():expected.remove((family,mode,seed));continue
            if not receipt.exists():continue
            digest=json.loads(receipt.read_text())['models'][mode];assert sha(ck)==digest
            with optional_lane(),(D/'run.log').open('ab',buffering=0)as log,subprocess.Popen(REMOTE+[f'cd {REMOTE_DIR} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u scale_demo_remote.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as proc:
                send(proc,json.dumps(dict(family=family,weight=digest)).encode());send(proc,ck.read_bytes());blob=recv(proc,'result.json');assert proc.wait()==0;write(target,blob)
            data=json.loads(blob);assert data['checkpoint']==digest
            ref=BASE/'demonstrations/roster.json'
            if ref.exists():assert [r['episode']for r in data['rows']]==[r['episode']for r in json.loads(ref.read_text())['cases']]
            expected.remove((family,mode,seed))
        if expected:time.sleep(15)
    write(D/'complete.json',json.dumps({p.name:sha(p)for p in D.glob('*_2400.json')},indent=2).encode())

if __name__=='__main__':main()
