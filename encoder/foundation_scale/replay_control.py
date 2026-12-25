"""Reconstruct camera inputs of an independently repeated fixed clock before its first divergence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from sim_client import Sim


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def run(root,official,cohort,task,start,count):
    key=f't{task:02d}_i{start:02d}_fixed8'
    a,b=[root/(size+'_'+cohort)/'native'/(key+'.npz') for size in ('small','large')]
    with np.load(a) as one,np.load(b) as two:
        n=min(len(one['action']),len(two['action']))
        delta=np.any(one['action'][:n]!=two['action'][:n],axis=1)
        if not delta.any():return
        first=int(np.flatnonzero(delta)[0]);commands=one['action'][:first].copy()
        cuts=one['cuts'].copy();state=one['q'][:first+1].copy()
        original=[str(one['sim_digest']),str(one['camera_digest'])]
    out=root/'repeat_audit'/key;out.mkdir(parents=True,exist_ok=True)
    records=[]
    suite='10' if cohort=='long' else '90'
    for trial in range(count):
        sim=Sim(port=17941,server=str(official/'code/sim_server.py'),log=str(out/f'sim{trial}.log'))
        try:
            obs=sim.fresh_reset(suite,task,start)
            init=sim.fingerprint()
            if init!=original[0]:raise ValueError('Different initial physics in the reconstruction')
            history=[];mark=0.
            for t in range(first+1):
                mark=max(mark,float(np.max(abs(obs['state']-state[t]))))
                if t in cuts or t==first:
                    history.append(dict(step=t,image=sha(obs['img']),wrist=sha(obs['wrist']),state=sha(obs['state'])))
                if t==first:
                    np.savez_compressed(out/f'query{trial}.npz',img=obs['img'],wrist=obs['wrist'],state=obs['state'],task=obs['task'])
                    break
                obs.update(sim.step(commands[t]))
            rec=dict(reset=init,final_physics=sim.fingerprint(),max_state_difference=mark,history=history)
        finally:
            sim.close()
        records.append(rec)
    channels={}
    for field in ('image','wrist','state'):
        channels[field]=[r['step'] for index,r in enumerate(records[0]['history'])
            if len({row['history'][index][field] for row in records})>1]
    report=dict(suite=suite,task=task,init=start,first_action_divergence=first,repeats=count,
                differing_query_observations=channels,different_fork_fingerprints=len({r['final_physics'] for r in records}),
                records=records)
    (out/'replay.json').write_text(json.dumps(report,indent=2))
    print(key,first,channels,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('official',type=Path)
    p.add_argument('cohort');p.add_argument('task',type=int);p.add_argument('start',type=int);p.add_argument('--count',type=int,default=6)
    a=p.parse_args();run(a.root,a.official,a.cohort,a.task,a.start,a.count)
