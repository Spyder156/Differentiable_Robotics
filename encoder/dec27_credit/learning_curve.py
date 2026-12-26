"""Prospective learning curves with the same source layouts, labels and input features."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import outcome_credit
from native_anchor import AnchorAssets
from prospective_eval import new_inputs
from standalone import train


SIZES = (1,3,10,30)
SEEDS = (11,22,33)
MODES = ('query_geometry','query_scalar')


def sources(storage,assets,proj):
    x,ids,groups = outcome_credit.gather(range(30),range(4),None,assets,proj)
    v,vids,_ = outcome_credit.gather(range(30,32),range(4),None,assets,proj)
    def target(keys):
        y = outcome_credit.labels(keys).astype(np.int8)
        return torch.as_tensor(y[:,1]-y[:,0],device=x.device,dtype=torch.float32)
    y,vy = target(ids),target(vids)
    rows={}
    for seed in SEEDS:
        order=np.random.default_rng(121000+seed).permutation(30)
        for size in SIZES:
            keep=np.flatnonzero(np.isin(groups,order[:size]))
            for mode in MODES:
                name=f'{mode}_{size}_{seed}'
                p=storage/(name+'.pt')
                train(x[keep],y[keep],v,vy,mode,seed,p)
                threshold=float(np.median(outcome_credit.forecast(v,p,mode)))
                rows[name]=dict(mode=mode,seed=seed,size=size,threshold=threshold,groups=order[:size].tolist(),
                                sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    (storage/'freeze.json').write_text(json.dumps(rows,indent=2))


def evaluate(storage,test,assets,proj):
    while len(list(test.glob('*.json')))<96:
        time.sleep(6)
    paths=sorted(p for p in test.glob('*.npz') if not p.stem.endswith('_terminal'))
    if len(paths)!=96:
        raise ValueError('Incomplete new-layout cohort')
    x,keys=new_inputs(paths,assets,proj)
    locked=json.loads((storage/'freeze.json').read_text())
    choices={}
    for name,row in locked.items():
        p=storage/(name+'.pt')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError(name)
        scores=outcome_credit.forecast(x,p,row['mode'])
        pair=scores.reshape(-1,2)
        choices[name]=dict(score=scores.tolist(),single=(scores>row['threshold']).tolist(),
                           paired=np.c_[pair[:,0]>pair[:,1],pair[:,1]>=pair[:,0]].reshape(-1).tolist())
    (storage/'choices.json').write_text(json.dumps(dict(ids=keys,arms=choices)))
    endpoints=outcome_credit.labels(keys,test).astype(int)
    info=[json.loads((test/(key.rsplit('_',1)[0]+'.json')).read_text()) for key in keys]
    conditions=np.array([r['condition'] for r in info]);layout=np.array([r['group'] for r in info])
    report={}
    for condition in sorted(set(conditions)):
        mask=conditions==condition
        result={}
        for name,values in choices.items():
            counts={}
            for rule in ('single','paired'):
                selected=np.array(values[rule],int)
                placement=endpoints[np.arange(len(keys)),selected]
                counts[rule]=dict(solved=int(placement[mask].sum()),calls=int(selected[mask].sum()),
                                  by_layout=[int(placement[mask&(layout==j)].sum()) for j in sorted(set(layout))],
                                  utility=float(np.mean(placement[mask]-.25*selected[mask])))
            result[name]=counts
        diffs=[]
        for size in SIZES:
            diffs.append(np.mean([result[f'query_geometry_{size}_{s}']['single']['solved']-result[f'query_scalar_{size}_{s}']['single']['solved'] for s in SEEDS])/mask.sum())
        report[condition]=dict(n=int(mask.sum()),arms=result,mean_signed_advantage=float(np.mean(diffs)),by_size_signed_advantage=diffs)
    (storage/'results.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    storage=Path(sys.argv[3]);storage.mkdir(exist_ok=True,parents=True)
    assets=AnchorAssets()
    with np.load('/dev/shm/dec27_repr/projections.npz') as f:
        proj=[torch.as_tensor(f[k],device='cuda') for k in ('mu0','basis0','mu1','basis1')]
    if not (storage/'freeze.json').exists(): sources(storage,assets,proj)
    evaluate(storage,Path(sys.argv[4]),assets,proj)
