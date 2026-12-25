"""Score only complete five-arm matched waves of horizon-conditioned native trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np


NAMES=['geometry','free','fixed','alternate_matched','alternate_ten']


def paired_contrasts(bank,complete):
    finished={(r['seed'],r['init']) for r in complete}
    if not finished:return {}
    # Use the largest fully crossed rectangle. Its means do not overweight the
    # earliest trained seed while additional starts are still running.
    seed_sets=((11,22,33),(11,22),(11,))
    picks=[(seeds,starts) for seeds in seed_sets for starts in ((30,31),(30,))
           if all((s,i) in finished for s in seeds for i in starts)]
    if not picks:return {}
    seeds,starts=max(picks,key=lambda x:(len(x[0])*len(x[1]),len(x[0])))
    summary={}
    for cohort,suites in [('familiar',('spatial','object','goal')),('heldout',('10',))]:
        tasks=[(s,t) for s in suites for t in (0,2,4,6,8)]
        comparisons={}
        for a,b in [('geometry','free'),('geometry','fixed'),('alternate_matched','alternate_ten')]:
            values=np.array([[[int(bank[(s,i,st,tid)][a][0])-int(bank[(s,i,st,tid)][b][0])
                               for i in starts] for st,tid in tasks] for s in seeds])
            rng=np.random.default_rng(251225)
            repeats=5000
            task_idx=np.concatenate([rng.choice([i for i,(st,_) in enumerate(tasks) if st==suite],(repeats,5)) for suite in suites],axis=1)
            seed_idx=rng.integers(len(seeds),size=(repeats,len(seeds),1,1))
            init_idx=rng.integers(len(starts),size=(repeats,1,len(tasks),len(starts)))
            draw=values[seed_idx,task_idx[:,None,:,None],init_idx].mean((1,2,3))
            comparisons[a+'_minus_'+b]=dict(estimate=float(values.mean()),cluster_95=np.quantile(draw,[.025,.975]).tolist(),
                wins=int((values>0).sum()),losses=int((values<0).sum()),ties=int((values==0).sum()))
        summary[cohort]=dict(seeds=seeds,starts=starts,tasks=len(tasks),comparisons=comparisons)
    return summary

def run(root):
    bank={}
    for path in sorted((root/'native').glob('*.npz')):
        with np.load(path) as z:
            key=(int(z['seed']),int(z['init']),str(z['suite']),int(z['task']))
            name=str(z['name']);steps=int(z['steps']);cuts=z['cuts']
            if name not in NAMES or not (len(z['action'])==len(z['q'])==steps):raise ValueError(path)
            assert all(np.count_nonzero((cuts>=20*i)&(cuts<20*i+20))==2 for i in range(steps//20))
            assert name not in bank.setdefault(key,{})
            bank[key][name]=(bool(z['success']),len(cuts),steps,(str(z['start_hash']),str(z['sim_digest'])))
    result=[]
    for seed,init in sorted({k[:2] for k in bank}):
        keys=[(seed,init,s,t) for s in ('spatial','object','goal','10') for t in (0,2,4,6,8)]
        if not all(set(bank.get(k,{}))==set(NAMES) for k in keys):continue
        for k in keys:
            assert len({v[3] for v in bank[k].values()})==1
        for group in ('familiar','heldout'):
            use=[k for k in keys if (k[2]=='10')==(group=='heldout')]
            arms={}
            for name in NAMES:
                data=[bank[k][name] for k in use]
                arms[name]=dict(success=sum(int(r[0]) for r in data),n=len(data),calls=sum(r[1] for r in data),
                                steps=sum(r[2] for r in data))
            result.append(dict(seed=seed,init=init,cohort=group,arms=arms))
    state=dict(complete=result,paired=paired_contrasts(bank,result),total_files=sum(len(v) for v in bank.values()))
    p=root/'native_summary.json';temp=p.with_suffix('.part');temp.write_text(json.dumps(state,indent=2));temp.replace(p)
    print('complete cohort sections',len(result),'files',state['total_files'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    a=p.parse_args();run(a.root)
