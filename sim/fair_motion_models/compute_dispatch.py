"""Run the scale/fairness audit one already-frozen actor at a time."""
import hashlib,json,subprocess,time
from pathlib import Path
from mirror import BASE,REMOTE,write
from optional import optional_lane
from contact_dispatch import send,recv

D=BASE/'compute';S=Path(__file__).parent


def main():
    D.mkdir(exist_ok=True);remote='/tmp/fair_motion_models';subprocess.run(REMOTE+[f'cat > {remote}/compute_audit.py'],input=(S/'compute_audit.py').read_bytes(),check=True)
    for family,modes,n in [('compact',('fixed','direct','turn','conventional'),9600),('intact',('fixed','direct','turn'),2400)]:
        folder=BASE/'models' if family=='compact'else BASE/'intact/models'
        for m in modes:
            out=D/f'{family}_{m}.json';p=folder/f'{m}_11_{n}.pt'
            if out.exists():continue
            while not p.exists():time.sleep(20)
            with optional_lane(),(D/'run.log').open('ab',buffering=0)as log,subprocess.Popen(REMOTE+[f'cd {remote} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u compute_audit.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as proc:
                blob=p.read_bytes();send(proc,json.dumps(dict(full=family=='intact',mode=m)).encode());send(proc,blob);r=json.loads(recv(proc,'audit.json'));assert proc.wait()==0;r['weights']=hashlib.sha256(blob).hexdigest();r['seed']=11;r['updates']=n;write(out,(json.dumps(r,indent=2)+'\n').encode())
    write(D/'complete.json',(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in D.glob('*.json')if f.name!='complete.json'},indent=2)+'\n').encode())

if __name__=='__main__':main()
