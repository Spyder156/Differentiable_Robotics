"""Reconstruct every head-to-head comparison from matched native command records."""
import json
import sys
from pathlib import Path
import numpy as np

def paired(delta,tasks):
    keys=np.unique(tasks); by=np.array([delta[tasks==k].mean() for k in keys])
    draws=np.random.default_rng(281219).integers(len(keys),size=(20000,len(keys)))
    return dict(mean=float(by.mean()),interval=np.quantile(by[draws].mean(1),[.025,.975]).tolist(),
                a_only=int((delta>0).sum()),b_only=int((delta<0).sum()),per_task=dict(zip(keys.tolist(),by.tolist())))

def offline(root):
    with np.load(root/'inputs.npz') as f:
        returns=f['success']; split=f['split'];eligible=f['eligible'];tasks=f['task']
    test=split=='test';ix=np.arange(len(tasks));masks={}
    summaries={}
    for regime,ordered in [('full',1),('quarter',1),('full',0)]:
        for kind in ('geometry','direct'):
            stem=f'{regime}_{kind}_ordered{ordered}';rows=[];individual=[]
            for seed in (11,22,33):
                with np.load(root/'models'/f'{regime}_{kind}_{seed}_ordered{ordered}.npz') as f:
                    s=f['score'];src=f['src']
                rows.append(s)
                choose=s>np.median(s[src])
                individual.append(int(returns[ix,choose.astype(int)][test].sum()))
            s=np.mean(rows,axis=0);choose=s>np.median(s[src])
            masks[stem]=returns[ix,choose.astype(int)][test].astype(int)
            summaries[stem]=dict(solves=int(masks[stem].sum()),test_n=int(test.sum()),individual=individual,
                                 selected_early=int(choose[test].sum()),source_n=int(src.sum()))
    return dict(methods=summaries,headroom=dict(early=int(returns[test,1].sum()),late=int(returns[test,0].sum()),
                hindsight=int(returns[test].max(1).sum()),eligible=int(eligible[test].sum())),
                intervals={f'{r}_ordered{o}':paired(masks[f'{r}_geometry_ordered{o}']-masks[f'{r}_direct_ordered{o}'],tasks[test])
                           for r,o in [('full',1),('quarter',1),('full',0)]})

def summarize(root):
    spec=json.loads((root/'live_protocol.json').read_text())
    modes=spec['variants'];records=[];full_blocks=0
    for c in spec['roster']:
        key='{suite}_t{task:02}_i{init:02}'.format(**c)
        for condition in spec['changes']:
            row=dict(key=key,task=f"{c['suite']}_{c['task']}",condition=condition,arms={})
            starts=set()
            for mode in modes:
                with np.load(root/'live'/f'{key}_{condition}_{mode}.npz',allow_pickle=False) as f:
                    t=int(f['steps']); starts.add((str(f['initial']),str(f['frame'])))
                    cuts=f['cuts']; commands=f['commands'];plans=f['plan']
                    if cuts[0]!=0 or len(commands)!=t:raise ValueError(key)
                    issue=np.searchsorted(cuts,np.arange(t),side='right')-1
                    if not np.array_equal(commands,plans[issue,np.arange(t)-cuts[issue]]):raise ValueError(('ordered commands',key,mode))
                    for b in range(0,t-11,12):
                        if np.sum((cuts>=b)&(cuts<b+12))!=2:raise ValueError(('unmatched quota',key,mode))
                        full_blocks+=1
                    row['arms'][mode]=dict(solved=int(f['success']),controls=t,calls=len(cuts),onset=int(f['onset']))
            if len(starts)!=1:raise ValueError(('unmatched reset',key))
            records.append(row)
    results={}
    for subset in ('all',*spec['changes']):
        rows=[r for r in records if subset=='all' or r['condition']==subset]
        y={m:np.array([r['arms'][m]['solved'] for r in rows]) for m in modes}
        tasks=np.array([r['task'] for r in rows])
        totals={m:dict(solved=int(y[m].sum()),n=len(rows),calls=sum(r['arms'][m]['calls'] for r in rows),
                       controls=sum(r['arms'][m]['controls'] for r in rows)) for m in modes}
        results[subset]=dict(totals=totals,paired={b:paired(y['geometry']-y[b],tasks) for b in modes if b!='geometry'})
    out=dict(native=results,retrospective_forks=offline(root),records=records,verified_blocks=full_blocks,
             verified_native_rollouts=len(records)*len(modes))
    path=root/'summary.json';tmp=path.with_suffix('.part');tmp.write_text(json.dumps(out,indent=2,allow_nan=False));tmp.replace(path)
    print(json.dumps(results['all'],indent=2))

if __name__=='__main__':summarize(Path(sys.argv[1]))
