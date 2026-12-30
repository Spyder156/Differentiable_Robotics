"""Archive the immutable cutter and compare source draws to the prespecified compact primary."""
import hashlib,json,subprocess,time
from pathlib import Path
from mirror import BASE,REMOTE,write

H=BASE/'curvature'

def get(k):
    command=f"cd /tmp/fair_motion_models && python -c \"import storage,sys;storage.SOCKET='/tmp/fair_motion_curvature_v1.sock';sys.stdout.buffer.write(storage.get('{k}'))\""
    return subprocess.check_output(REMOTE+[command],stderr=subprocess.DEVNULL)


def main():
    done={}
    while True:
        try:
            items=json.loads(get('list'))
            for k,d in items.items():
                if k in done:continue
                p=H/k
                if not p.is_file():
                    blob=get(k);assert hashlib.sha256(blob).hexdigest()==d;write(p,blob)
                else:assert hashlib.sha256(p.read_bytes()).hexdigest()==d
                done[k]=d
            for s in (11,22,33):
                for n in (600,2400,9600):
                    paths=[H/'models'/f'{m}_{s}_{n}.json'for m in ('magnitude','magnitude_stop')];dest=H/'models'/f'family_{s}_{n}.json';prior=BASE/'models'/f'turn_{s}_{n}.json'
                    if dest.exists()or not prior.is_file()or not all(p.is_file()for p in paths):continue
                    a,b,c=(json.loads(p.read_text())for p in [*paths,prior]);assert a['initial_state_sha256']==b['initial_state_sha256']==c['initial_state_sha256'] and a['schedule_sha256']==b['schedule_sha256']==c['schedule_sha256'];write(dest,(json.dumps({r['mode']:r['weights']for r in(a,b,c)},indent=2)+'\n').encode())
            if 'fit.complete'in items:
                assert len(list((H/'models').glob('family_*.json')))==9;write(H/'archive_verified.json',(json.dumps(done,indent=2)+'\n').encode());return
        except (subprocess.CalledProcessError,OSError,ValueError):pass
        time.sleep(10)

if __name__=='__main__':main()
