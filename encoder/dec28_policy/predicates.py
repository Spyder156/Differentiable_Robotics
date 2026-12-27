"""Replay already-sealed native actions and verify the complete physical path before reading subgoals."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
from train_actor import ROOT,atomic
from sim_client import Sim


def process(sim,source,out):
    with np.load(source) as d:
        su=str(d['suite']);ta=int(d['task']);init=int(d['init']);obs=sim.fresh_reset(su,ta,init)
        if sim.fingerprint()!=str(d['reset']):raise ValueError('Replay initial physical mismatch')
        result=sim.replay_goals(d['applied']);qhash=hashlib.sha256(np.ascontiguousarray(d['q']).tobytes()).hexdigest()
        rgbhash=hashlib.sha256(np.ascontiguousarray(d['rgb'][-1]).tobytes()).hexdigest()
        verified=(qhash==result['q_digest'] and rgbhash==result['terminal_digest'] and bool(d['success'])==result['done'])
        flags=np.array(result['flags'],bool)
        atomic(out,dict(suite=su,task=ta,init=init,actor=str(d['actor']),clock=str(d['clock']),goal=result['goals'],steps=len(flags)-1,
              goal_ever=flags.any(0).tolist(),goal_final=flags[-1].tolist(),first_tick=[int(np.argmax(f)) if f.any() else None for f in flags.T],
              replay_exact=verified,verified_states=qhash==result['q_digest'],verified_camera=rgbhash==result['terminal_digest'],
              success=int(d['success']),source=str(source.relative_to(ROOT))))
        if not verified:print('REPLAY DISCREPANCY',source,flush=True)


def run():
    # All source-independent held-out LIBERO-10 cases at fit seed11 across 3 encoders and 3 clocks,
    # including two native initial states on each of four instructions (72 physical paths).
    arms=[f'{r}_11_{k}' for r in ('dino','predictive','straight') for k in ('fixed','signed','direct')]
    sims=[Sim(port=18850+i,server=str(ROOT/'code/sim_server.py'),log=str(ROOT/'logs'/f'subgoals{i}.log')) for i in range(2)]
    try:
        while True:
            pending=[];expected=0
            for arm in arms:
                folder=ROOT/'predicates'/arm;folder.mkdir(parents=True,exist_ok=True)
                for t in (0,2,5,8):
                    for i in (9,31):
                        expected+=1;p=ROOT/'native/test'/arm/f'10_{t}_{i}_r0.npz';out=folder/(p.stem+'.json')
                        if p.exists() and not out.exists():pending.append((p,out))
            with ThreadPoolExecutor(2) as pool:
                for j in range(0,len(pending),2):list(pool.map(lambda v:process(sims[v[0]],*v[1]),enumerate(pending[j:j+2])))
            if sum(len(list((ROOT/'predicates'/a).glob('*.json'))) for a in arms)==expected:return
            time.sleep(30)
    finally:
        for s in sims:s.close()


if __name__=='__main__':run()
