"""Frozen second-seed full-task replication using the original exact reset and observations."""
import os,time
from pathlib import Path
import torch
from native import CASES,Sim,episode
from network import NativePolicy
from data import sha
from extra_native import wait
def run(r,j):
    if not wait(r/'final_fits.ready',r):return
    os.environ.update(LIBERO_CONFIG_PATH=str(r/'cfg'),PYTHONPATH='/opt/aktok_recovery_sim/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
    torch.set_num_threads(1)
    sim=Sim(32770+j,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(r/'code/native_server.py'),log=str(r/'logs'/f'final_sim{j}.log'))
    wide=[(s,k,24) for s in ('spatial','object','goal','10') for k in range(10) if k not in (0,4)]
    later=max(int(p.stem.split('_')[-1]) for p in (r/'models').glob('stock_22_*.json'));assert later>24000
    try:
        for mode,schedule,step in [('stock','fixed',24000),('mixed','fixed',24000),('turn','turn',24000),('turn','fixed',24000),('stock','fixed',later)]:
            p=r/'models'/f'{mode}_22_{step}.pt';ck=sha(p);pol=NativePolicy(p,schedule=schedule)
            for case in (CASES+(wide if step==24000 else []))[j::4]:
                if (r/'stop_new_work').exists():return
                episode(sim,pol,case,r,ck,mode,22,step,schedule)
    finally:sim.close()
    (r/f'final_{j}.ready').touch()
if __name__=='__main__':
    import sys
    run(Path('/workspace/stock_act_pair'),int(sys.argv[1]))
