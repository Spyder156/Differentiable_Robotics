"""Prospectively fixed full-roster coverage, matched GPU time, and second seed endpoint."""
import argparse,json,os,time
from pathlib import Path
from network import NativePolicy
from data import sha
from native import Sim,episode,CASES
import torch
def wait(p,r):
    while not p.exists():
        if (r/'stop_new_work').exists():return False
        time.sleep(5)
    return True
def run(r,j,width):
    os.environ.update(LIBERO_CONFIG_PATH=str(r/'cfg'),PYTHONPATH='/opt/aktok_recovery_sim/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',OMP_NUM_THREADS='1')
    torch.set_num_threads(1)
    if not wait(r/f'native_{j}_extended.ready',r):return
    sim=Sim(32760+j,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(r/'code/native_server.py'),log=str(r/'logs'/f'extra_sim{j}.log'))
    order=[('wide',11,24000),('time_match',11,None),('seed_replication',22,9600)]
    try:
        for kind,seed,steps in order:
            if kind=='time_match':
                if not wait(r/'extended.ready',r):return
                steps=max(int(p.stem.split('_')[-1]) for p in (r/'models').glob('stock_11_*.json'))
                assert steps>=24000
            if kind=='wide':
                cases=[(s,k,24) for s in ('spatial','object','goal','10') for k in range(10) if k not in (0,4)]
            else:cases=CASES
            if kind=='time_match':arms=[('stock','fixed')]
            else:arms=[('stock','fixed'),('mixed','fixed'),('turn','turn'),('turn','fixed')]
            for mode,schedule in arms:
                p=r/'models'/f'{mode}_{seed}_{steps}.pt'
                if not wait(p.with_suffix('.json'),r):return
                ck=sha(p);assert ck==json.loads(p.with_suffix('.json').read_text())['sha256']
                pol=NativePolicy(p,schedule=schedule)
                for case in cases[j::width]:
                    if (r/'stop_new_work').exists():return
                    episode(sim,pol,case,r,ck,mode,seed,steps,schedule)
                del pol
    finally:sim.close()
    (r/f'extra_{j}.ready').touch()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('r',type=Path);p.add_argument('j',type=int);p.add_argument('width',type=int);run(**vars(p.parse_args()))
