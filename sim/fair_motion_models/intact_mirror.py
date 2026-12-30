"""Verify progressive packets against the producer digest before releasing worker memory."""
import hashlib,json,subprocess,time
from pathlib import Path
from mirror import BASE,REMOTE,write

ROOT=BASE/'intact';DIRECTORY='/tmp/fair_motion_models'


def verify(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return h.hexdigest()


def release(tag,sha):
    if tag=='direct_11_2400'and (ROOT/'hold_ack_at_direct_11_2400').exists():return
    assert len(sha)==64 and all(c in '0123456789abcdef'for c in sha)
    subprocess.run(REMOTE+[f'echo {sha} > {DIRECTORY}/intact_archived_{tag}'],check=True)


def families():
    for s in (11,22,33):
        for n in (600,2400):
            target=ROOT/'models'/f'family_{s}_{n}.json'
            if target.exists():continue
            paths=[ROOT/'models'/f'{m}_{s}_{n}.json'for m in ('fixed','direct','turn')]
            if not all(p.exists()for p in paths):continue
            vals=[json.loads(p.read_text())for p in paths]
            assert len({v['initial_state_sha256']for v in vals})==len({v['schedule_sha256']for v in vals})==1
            assert all(v['image_initial_sha256']!=v['image_final_sha256'] and len(v['first_gradient_l2'])>=17 for v in vals)
            summary=dict(seed=s,updates=n,models={v['mode']:v['weights']for v in vals},thresholds={v['mode']:v['calibration']['threshold']for v in vals},source=vals[0]['source'],schedule=vals[0]['schedule_sha256'])
            write(target,(json.dumps(summary,indent=2)+'\n').encode())


def main():
    done={}
    while True:
        try:
            items=json.loads(subprocess.check_output(REMOTE+[f'python {DIRECTORY}/intact_mail.py list'],stderr=subprocess.DEVNULL))
            for key,sha in items.items():
                if key in done:continue
                path=ROOT/key;path.parent.mkdir(exist_ok=True,parents=True)
                if not path.exists():
                    tmp=path.with_suffix(path.suffix+'.partial')
                    with tmp.open('wb')as f:subprocess.run(REMOTE+[f'python {DIRECTORY}/intact_mail.py {key}'],stdout=f,check=True)
                    assert verify(tmp)==sha;tmp.replace(path)
                else:assert verify(path)==sha
                done[key]=sha;print(key,sha,flush=True)
                if key.endswith('.pt'):release(path.stem,sha)
            families()
            if 'fit.complete' in items:
                assert len(list((ROOT/'models').glob('family_*.json')))==6
                write(ROOT/'archive_verified.json',(json.dumps(done,indent=2)+'\n').encode());return
        except (subprocess.CalledProcessError,OSError,ValueError)as e:print(str(e)[:150],flush=True)
        time.sleep(8)

if __name__=='__main__':main()
