"""Run the post-recovery source exposure audit after the owned cache reader has exited normally."""
import json,subprocess,time
from pathlib import Path
from mirror import REMOTE,BASE,write
from optional import optional_lane

S=Path(__file__).parent;D='/tmp/fair_motion_models'

def main():
    while not (BASE/'pixel_cache_released.json').exists():time.sleep(10)
    subprocess.run(REMOTE+[f'cat > {D}/exposures.py'],input=(S/'exposures.py').read_bytes(),check=True)
    with optional_lane():out=subprocess.check_output(REMOTE+[f'cd {D} && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python exposures.py']);r=json.loads(out)
    for k,v in r.items():
        b,s,n=k.split('_');base=BASE/'models' if b=='b16'else BASE/'intact/models';f=base/f'fixed_{s[1:]}_{n}.json'
        if f.exists():assert json.loads(f.read_text())['schedule_sha256']==v['schedule_sha256']
    write(BASE/'source_exposures.json',out)

if __name__=='__main__':main()
