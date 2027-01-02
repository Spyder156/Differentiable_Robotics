"""Closed-loop equal-start rollout and gate audit. Goals are read after commands finish."""
import argparse,hashlib,itertools,json,os,time
from pathlib import Path
import numpy as np
import torch
from network import NativePolicy
from sim_client import Sim
from data import dump,sha
CASES=list(itertools.product(('spatial','object','goal','10'),(0,4),(24,41)))
def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
def episode(sim,policy,case,root,ck,mode,seed,step,schedule):
    suite,task,init=case;cid=f'{suite}_t{task:02d}_i{init:02d}'
    out=root/'native'/f'{mode}_{seed}_{step}_{schedule}'/cid
    if out.with_suffix('.json').exists():return
    out.parent.mkdir(parents=True,exist_ok=True)
    obs=sim.fresh_reset(suite,task,init);initial=sim.fingerprint();sensors=digest(obs['img'],obs['wrist'],obs['state'])
    language=obs['task'];horizon=obs['max_steps'];assert 0<=init<obs['n_init']
    policy.reset(seed=0);q=[];actions=[];launch=[];film=[];times=[]
    for t in range(horizon):
        q.append(obs['state'])
        if t%10==0:film.append(np.concatenate((obs['img'][::4,::4],obs['wrist'][::4,::4]),axis=1));times.append(t)
        action,info=policy.step(obs['img'],obs['wrist'],obs['state'],language)
        assert np.isfinite(action).all() and action.shape==(7,)
        if info['start']:launch.append(t)
        actions.append(action);obs=sim.step(action)
        if obs['done']:break
    sim._send(dict(cmd='act_goal'));goals=sim._recv();success=bool(all(goals))
    assert success==obs['success']
    n=len(actions)
    for block in range(n//60):assert sum(60*block<=a<60*(block+1) for a in launch)==6
    assert max(np.diff(launch+[n]))<=20 and launch[0]==0
    if schedule=='fixed':assert launch==list(range(0,n,10))
    temp=out.with_suffix('.part')
    with temp.open('wb') as f:np.savez_compressed(f,q=np.array(q),actions=np.array(actions),launch=np.array(launch),film=np.array(film),film_ticks=np.array(times),end_q=obs['state'])
    p=out.with_suffix('.npz');temp.replace(p)
    dump(out.with_suffix('.json'),dict(case=cid,suite=suite,task=task,init=init,language=language,initial=initial,sensors=sensors,
         seed=seed,mode=mode,budget=step,schedule=schedule,native_goal=success,goals=goals,n_steps=n,calls=len(launch),horizon=horizon,
         sha256=sha(p),checkpoint=ck,launch=launch))
def run(root,shard,workers,extended=False):
    os.environ.update(LIBERO_CONFIG_PATH=str(root/'cfg'),PYTHONPATH='/opt/aktok_recovery_sim/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',OMP_NUM_THREADS='1')
    torch.set_num_threads(1);sim=None
    try:
        series=((9600,11),(24000,11)) if extended else ((1200,11),(400,11),(1200,22),(400,22),(3600,11),(3600,22))
        for step,seed in series:
            while not all((root/'models'/f'{m}_{seed}_{step}.json').exists() for m in ('stock','mixed','turn')):
                if (root/'stop_new_work').exists():return
                time.sleep(5)
            if sim is None:sim=Sim(32750+shard+(4 if extended else 0),venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(root/'code/native_server.py'),log=root/'logs'/f'sim{shard}.log')
            for mode,schedule in [('stock','fixed'),('mixed','fixed'),('turn','turn'),('turn','fixed')]:
                p=root/'models'/f'{mode}_{seed}_{step}.pt';ck=sha(p);assert ck==json.loads(p.with_suffix('.json').read_text())['sha256']
                pol=NativePolicy(p,schedule=schedule)
                for case in CASES[shard::workers]:
                    if (root/'stop_new_work').exists():return
                    episode(sim,pol,case,root,ck,mode,seed,step,schedule)
                del pol
    finally:
        if sim is not None:sim.close()
    (root/f'native_{shard}{"_extended" if extended else ""}.ready').touch()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('shard',type=int);a.add_argument('workers',type=int);a.add_argument('--extended',action='store_true');run(**vars(a.parse_args()))
