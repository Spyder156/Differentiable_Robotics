"""Compare two training histories on identical live starts, including release-time action parity."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from native import Online,Vision,branch,write_json
from sim_client import Sim
from study import Policy,HISTORY,KINDS,SEEDS,TOTAL
from train import Data,recurrent
from report import cluster

def roster():
    tasks=[(s,i) for s in ('object','spatial','goal') for i in (1,6)]+[('10',i) for i in range(6)]
    return [(s,t,i,seed) for i in (16,43) for s,t in tasks for seed in SEEDS]

@torch.inference_mode()
def run(root,lane,lanes):
    vision=Vision(Path('/workspace/aktok'));ds=Data(root);models={};parity={}
    for mode in ('teacher','self'):
        for seed in SEEDS:
            for k in KINDS:
                state=torch.load(root/'models'/f'{mode}_{k}_{seed}.pt',weights_only=True,map_location='cuda')
                net=Policy({n:state[n] for n in ('zm','zs','qm','qs','am','ast')},ds.lang.shape[1]).cuda().eval();net.load_state_dict(state)
                models[mode,k,seed]=net
                b=ds.batch([ds.tr[(seed+17)%len(ds.tr)]])
                _,ref,cut,_=recurrent(net,b,'self',k)
                z,q,prev,lang,_=b
                on=Online(net,lang[0],k);on.prior=deque([((z[:,i]-net.zm)/net.zs,q[:,i],prev[:,i]) for i in range(HISTORY)],maxlen=HISTORY)
                pred=[]
                for t in range(TOTAL):
                    if not t:on.cmd=prev[:,HISTORY]
                    _,y=on.step(z[0,HISTORY+t],q[0,HISTORY+t].cpu().numpy(),t);pred.append(y)
                diff=float((torch.stack(pred)-ref[0]).abs().max())
                if on.cuts!=[0,int(cut)] or diff>.003:raise ValueError(('Deployment parity',mode,k,seed,diff,on.cuts,int(cut)))
                parity[f'{mode}_{k}_{seed}']=dict(cuts=on.cuts,error=diff)
    write_json(root/f'native_parity_{lane}.json',parity);(root/'native').mkdir(exist_ok=True)
    sims=[]
    try:
        for i in range(3):sims.append(Sim(port=23400+5*lane+i,server=str(root/'code/sim_server.py'),log=str(root/f'sim_{lane}_{i}.log')))
        with ThreadPoolExecutor(max_workers=3) as pool:
            for j,(s,t,i,seed) in enumerate(roster()):
                if j%lanes!=lane:continue
                for mode in ('teacher','self'):
                    branch(root,sims,pool,vision,models,(s,t,i,seed,mode,list(KINDS)),'clean')
    finally:
        for sim in sims:sim.close()
    (root/f'lane{lane}.complete').write_text('ok')

def summarize(root):
    records=[]
    for s,t,i,seed in roster():
        initial=set();row=dict(suite=s,task=t,init=i,seed=seed,arms={})
        for m in ('teacher','self'):
            key=f'{s}_{t:02}_{i:02}_{m}_{seed}_clean'
            with np.load(root/'native'/(key+'.npz')) as f:
                initial.add((str(f['initial']),str(f['frame'])))
                for k in KINDS:
                    c=f[k+'_cuts'];n=int(f[k+'_steps'])
                    assert all(((c>=p)&(c<p+24)).sum()==2 for p in range(0,n-23,24))
                    a=f[k+'_commands'];actual=f[k+'_applied'];assert np.array_equal(actual,a) and len(a)==n
                    row['arms'][m+'_'+k]=dict(solved=int(f[k+'_success']),flips=int(np.sum(np.diff(a[:,6])!=0)),steps=n)
        if len(initial)!=1:raise ValueError(('Mismatched starts',row))
        row['initial']=list(initial)[0];records.append(row)
    cohorts={}
    for group in ('familiar','heldout'):
        chosen=[r for r in records if (r['suite']=='10')==(group=='heldout')]
        tasks=np.array([f"{r['suite']}_{r['task']}" for r in chosen])
        out={m+'_'+k:np.array([r['arms'][m+'_'+k]['solved'] for r in chosen]) for m in ('teacher','self') for k in KINDS}
        pairs=[('self_'+k,'teacher_'+k) for k in KINDS]+[('self_geometry','self_'+k) for k in ('fixed','direct')]
        cohorts[group]=dict(arms={k:dict(solved=int(v.sum()),n=len(v)) for k,v in out.items()},
               contrast={a+'_minus_'+b:dict(**cluster(out[a]-out[b],tasks),gains=int(np.sum(out[a]>out[b])),losses=int(np.sum(out[a]<out[b]))) for a,b in pairs})
    write_json(root/'native_results.json',dict(rollouts=len(records)*6,cohorts=cohorts,records=records))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--lane',type=int,default=0);p.add_argument('--lanes',type=int,default=2);p.add_argument('--summary',action='store_true')
    a=p.parse_args();torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    if a.summary:summarize(a.root)
    else:run(a.root,a.lane,a.lanes)
