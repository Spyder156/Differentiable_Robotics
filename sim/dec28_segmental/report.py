"""Paired native results with task-cluster uncertainty and same-weight timing swaps."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np


def native(folder,expected):
    paths=sorted(folder.glob('*.json')) if isinstance(folder,Path) else sorted(p for f in folder for p in f.glob('*.json'))
    if len(paths)!=expected:return None
    trials=defaultdict(dict);reset={};roster=set()
    for p in paths:
        r=json.loads(p.read_text());state=(r['suite'],r['task'],r['init']);key=state+(r['seed'],)
        sig=(r['initial'],r['camera']);prev=reset.setdefault(state,sig)
        if sig!=prev:raise ValueError(('Unmatched reset',p))
        method=r['kind']+'/'+r['mode']
        if key in trials[method]:raise ValueError(('Duplicate',p))
        trials[method][key]=(r['success'],len(r['cut']),r['ticks']);roster.add(key)
    if any(set(v)!=roster for v in trials.values()):raise ValueError('Incomplete pairings')
    keys=sorted(roster);suites=np.array([k[0] for k in keys]);tasks=np.array([f'{k[0]}_{k[1]}' for k in keys])
    class_indices={'all':np.ones(len(keys),dtype=bool),'familiar':suites!='10','heldout_long':suites=='10'}
    out={'n':expected,'fresh_resets':len(reset),'rates':{},'paired':{}}
    values={m:np.array([rs[k] for k in keys],dtype=float) for m,rs in trials.items()}
    for m,a in values.items():
        out['rates'][m]={part:dict(success=int(a[ix,0].sum()),n=int(ix.sum()),calls=int(a[ix,1].sum()),steps=int(a[ix,2].sum())) for part,ix in class_indices.items()}
    clusters=np.unique(tasks);ids=np.random.default_rng(8191).integers(len(clusters),size=(12000,len(clusters)))
    for a in sorted(values):
        for b in sorted(values):
            if a==b:continue
            delta=values[a][:,0]-values[b][:,0]
            means=np.array([delta[tasks==t].mean() for t in clusters])
            out['paired'][a+' minus '+b]=dict(delta=float(delta.mean()),a_only=int((delta>0).sum()),b_only=int((delta<0).sum()),
                                              task_interval=np.quantile(means[ids].mean(1),[.025,.975]).tolist())
    return out


def summary(root):
    files=[('canonical',root/'native',240),('metric_inertia',root/'metric/live_inertia',384),('metric_dino',root/'metric/live_raw',384),
           ('execute_direct',root/'execution/native_direct',432),('execute_signed',root/'execution/native_signed',432),('execute_joint',[root/'execution/native_signed',root/'execution/native_direct'],864)]
    out={}
    for key,folder,n in files:
        r=native(folder,n)
        if r:out[key]=r
    probe={}
    for kind in ('direct','signed','fixed'):
        receipts=sorted(root.glob(kind+'_*.json'))
        if len(receipts)!=3:continue
        stats=[json.loads(p.read_text())['test']['macro'] for p in receipts]
        probe[kind]={k:float(np.mean([d[k] for d in stats])) for k in stats[0]}
    metric={}
    for source in ('inertia','raw'):
        for kind in ('native','whitened','fixed','direct'):
            files=sorted((root/'metric').glob(source+'_'+kind+'_*.json'))
            if len(files)!=3:continue
            stats=[json.loads(p.read_text()) for p in files]
            metric[source+'_'+kind]=dict(online=float(np.mean([r['test']['macro']['native'] for r in stats])),
                                         fixed=float(np.mean([r['test']['macro']['fixed'] for r in stats])),
                                         swap=None if stats[0]['alternate'] is None else float(np.mean([r['alternate']['macro']['native'] for r in stats])))
    risk={}
    for arm in ('direct_full','signed_full','direct_stop','signed_stop'):
        files=sorted((root/'execution').glob(arm+'_*.json'))
        if len(files)!=3:continue
        d=[json.loads(p.read_text()) for p in files]
        risk[arm]={k:float(np.mean([r[k]['macro']['mean'] for r in d])) for k in ('stochastic','original_marginal')}
        risk[arm]['median']=float(np.mean([r['test']['macro']['native'] for r in d]))
    dest=root/'study_summary.json';tmp=dest.with_suffix('.part')
    tmp.write_text(json.dumps(dict(native=out,offline=probe,metric_offline=metric,execution_offline=risk),allow_nan=False));tmp.replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);summary(p.parse_args().root)
