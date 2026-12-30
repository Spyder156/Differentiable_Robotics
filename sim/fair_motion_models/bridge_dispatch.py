"""Protect higher-priority fits, then verify the B2 resolution-matched capacity comparison."""
import hashlib,json,subprocess,time
from pathlib import Path
from mirror import BASE,REMOTE,write
from optional import optional_lane

H=BASE/'bridge';S=Path(__file__).parent;DIR='/tmp/fair_motion_models';SOCK='/tmp/fair_motion_bridge_v1.sock'


def get(k):
    return subprocess.check_output(REMOTE+[f"cd {DIR} && python -c \"import sys,storage;storage.SOCKET='{SOCK}';sys.stdout.buffer.write(storage.get('{k}'))\""],stderr=subprocess.DEVNULL)


def wait(p):
    while not p.exists():time.sleep(15)


def main():
    H.mkdir(exist_ok=True);code=H/'code';code.mkdir(exist_ok=True)
    for n in ('bridge.py','bridge_fit.py','bridge_bank.py','bridge_protocol.json'):
        v=(S/n).read_bytes();write(code/n,v);subprocess.run(REMOTE+[f'cat > {DIR}/{n}'],input=v,check=True)
    for p in [BASE/'intact/models/family_11_2400.json',BASE/'curvature_credit/model_lock.json',BASE/'pixel_cache_released.json']:wait(p)
    if subprocess.run(REMOTE+[f'test -f {DIR}/bridge.ready']).returncode:
        with optional_lane():
            subprocess.run(REMOTE+[f'cd {DIR} && (nohup python -u bridge_fit.py > bridge_fit.log 2>&1 < /dev/null &)'],check=True)
            for _ in range(120):
                if not subprocess.run(REMOTE+[f'test -f {DIR}/bridge.ready']).returncode:break
                time.sleep(4)
            else:raise RuntimeError('See bridge_fit.log')
    done={}
    while True:
        try:
            items=json.loads(get('list'))
            for k,s in items.items():
                if k in done:continue
                p=H/k
                if not p.is_file():
                    b=get(k);assert hashlib.sha256(b).hexdigest()==s;write(p,b)
                else:assert hashlib.sha256(p.read_bytes()).hexdigest()==s
                done[k]=s
            for seed in (11,22,33):
                for n in (600,2400):
                    dest=H/'models'/f'family_{seed}_{n}.json';pp=[H/'models'/f'{m}_{seed}_{n}.json'for m in ('fixed','direct','turn')];matched=BASE/'intact/models'/dest.name
                    if dest.exists()or not all(p.is_file()for p in pp)or not matched.exists():continue
                    r=[json.loads(p.read_text())for p in pp];independent=json.loads(matched.read_text());assert all(v['schedule_sha256']==independent['schedule']for v in r)
                    assert len({v['initial_state_sha256']for v in r})==len({v['shared_intact_initializer']for v in r})==1
                    brief=dict(seed=seed,updates=n,models={v['mode']:v['weights']for v in r},thresholds={v['mode']:v['calibration']['threshold']for v in r},shared_schedule=independent['schedule'],intact_family_sha=hashlib.sha256(matched.read_bytes()).hexdigest(),projection_initializer=r[0]['projection_initializer'],shared_intact_initializer=r[0]['shared_intact_initializer']);write(dest,(json.dumps(brief,indent=2)+'\n').encode())
            if 'fit.complete'in items and len(list((H/'models').glob('family_*.json')))==6:
                write(H/'archive_verified.json',(json.dumps(done,indent=2)+'\n').encode());return
        except (OSError,subprocess.CalledProcessError,ValueError):pass
        time.sleep(10)

if __name__=='__main__':main()
