"""Grade the full paired source-frozen extension using a single native GPU lease."""
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/workspace/full_pi_pilot')


def score(mode,budget,force_fixed=False):
    snapshot=ROOT/'outputs'/mode/f'step{budget:06d}'
    arm=mode+'_at_fixed' if force_fixed else mode
    if (ROOT/'native/trials'/arm/snapshot.name/'verified.json').is_file():return True
    cmd=['bash','code/job.sh','eval','flock','-x','activity/gpu.lock',str(ROOT/'venv/bin/python'),'-u','code/native.py','score','--snapshot',str(snapshot),'--port','33112']
    if force_fixed:cmd+=['--schedule','fixed']
    proc=subprocess.run(cmd,cwd=ROOT)
    if proc.returncode==75:return False
    proc.check_returncode();return True


def main():
    os.environ.update(OPENPI_DATA_HOME=str(ROOT/'assets/openpi-cache'),JAX_COMPILATION_CACHE_DIR=str(ROOT/'jax_cache'),JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS='1',XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(ROOT/'code/actor')+':'+str(ROOT/'code'))
    while True:
        if (ROOT/'stop_new_work').exists():return
        candidates=[n for n in (2048,512,128) if all((ROOT/'outputs'/k/f'step{n:06d}'/'receipt.json').exists() for k in ('stock','turn'))]
        action=None
        for n in candidates:
            for mode,control in [('stock',False),('turn',False),('turn',True)]:
                tag=mode+'_at_fixed' if control else mode
                if not (ROOT/'native/trials'/tag/f'step{n:06d}'/'verified.json').exists():
                    action=mode,n,control;break
            if action:break
        if action:
            if not score(*action):return
        elif len(candidates)==3:return
        else:time.sleep(12)


if __name__=='__main__':main()
