"""Verify both completed study archives before freeing the one owned source cache."""
import json,subprocess,time
from pathlib import Path
from mirror import REMOTE,BASE,write

S=Path(__file__).parent;D='/tmp/fair_motion_models'


def main():
    for n in ('release_cache','exposures'):subprocess.run(REMOTE+[f'cat > {D}/{n}.py'],input=(S/(n+'.py')).read_bytes(),check=True)
    for p in [BASE/'mailbox_verified.json',BASE/'curvature/mailbox_verified.json']:
        while not p.exists():time.sleep(10)
    p=BASE/'pixel_cache_released.json'
    if not p.exists():
        out=subprocess.check_output(REMOTE+[f'cd {D} && if test -f pixel_cache_released.json; then cat pixel_cache_released.json; else python release_cache.py; fi']);r=json.loads(out);assert r['physical_after']==0 and r['physical_before']>3_000_000_000;write(p,out)
    from optional import optional_lane
    with optional_lane():out=subprocess.check_output(REMOTE+[f'cd {D} && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python exposures.py']);r=json.loads(out)
    for k,v in r.items():
        b,s,n=k.split('_');base=BASE/'models' if b=='b16'else BASE/'intact/models';f=base/f'fixed_{s[1:]}_{n}.json'
        if f.exists():assert json.loads(f.read_text())['schedule_sha256']==v['schedule_sha256']
    write(BASE/'source_exposures.json',out)

if __name__=='__main__':main()
