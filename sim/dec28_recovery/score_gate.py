"""Prospective placements, unnecessary retries, physical action cost and scene-paired comparisons."""
from pathlib import Path
import json,sys
import numpy as np
def evaluate(root):
    folder=root/'labels/test';items=[];deployed=[];keys=None
    for path in sorted(folder.glob('g*.json')):
        r=json.loads(path.read_text());seal=json.loads(path.with_name(path.stem+'_precommit.lock').read_text());dig=r['digest']
        if dig!=seal['digest'] or r['online']!=seal['online']:raise ValueError('Precommit differs from physical state')
        d=r['online'];first=r['branches'][0]
        if first['chosen']!=d['selected']:raise ValueError('Selected policy did not execute before counterfactuals')
        deployed.append(dict(id=path.stem,**d,success=bool(first['success'][d['goal']]),group=r['group'],condition=r['condition']+'_'+r['disturbance']))
        arms={b['chosen']:b for b in r['branches']};assert set(arms)=={-1,0,1}
        length={}
        for c in arms:
            with np.load(folder/(path.stem+f'_b{c+1}.npz')) as f:
                a=f['action'];q=f['q'];assert len(a)==len(q) and a.shape[1]==7 and np.isfinite(a).all() and len(a)>0
                length[c]=len(a)
        for g in [0,1]:
            contacts=r['initial']['contact'];initial='target_contact' if contacts[g] else 'other_contact' if contacts[1-g] else 'empty_contact'
            items.append(dict(condition=r['condition']+'_'+r['disturbance'],group=r['group'],goal=g,initial=initial,
                           endpoints=[arms[-1]['success'][g],arms[g]['success'][g]],cost=[length[-1],length[g]],gates=seal['predictions']))
    if len(deployed)!=200:raise ValueError(f'Expected 200 physical starts but got {len(deployed)}')
    groups=np.array([r['group']for r in items]);a=np.array([r['endpoints']for r in items],int);cost=np.array([r['cost']for r in items],int)
    idx=np.arange(len(a));masks={'all':np.ones(len(a),bool)}
    for axis in ['condition','initial']:
        for v in sorted(set(r[axis] for r in items)):masks[v]=np.array([r[axis]==v for r in items])
    for g in [0,1]:
        name=['white','red'][g];gm=np.array([r['goal']==g for r in items]);masks['goal_'+name]=gm
        for label in sorted(set(r['condition'] for r in items)):masks[label+'_'+name]=gm&masks[label]
    result={}
    for name,mask in masks.items():
        stat={};selected=np.flatnonzero(mask);N=int(mask.sum())
        if not N:continue
        for k in items[0]['gates']:
            scores=np.array([r['gates'][k]['score'][r['goal']]for r in items]);rec={}
            compare=scores.reshape(-1,2)
            for rule in ['utility','median','fixed','one_per_pair']:
                if rule=='one_per_pair':trigger=np.c_[compare[:,0]>compare[:,1],compare[:,1]>=compare[:,0]].ravel().astype(int)
                else:trigger=np.asarray([r['gates'][k][rule][r['goal']]for r in items],int)
                success=a[idx,trigger];calls=int(trigger[mask].sum());gain=(a[:,1]-a[:,0])[mask]
                rec[rule]=dict(success=int(success[mask].sum()),calls=calls,
                    controls=int(cost[idx,trigger][mask].sum()),unnecessary_retry=int(np.sum(mask&(trigger==1)&(a[:,0]==1))),
                    missed_possible_recovery=int(np.sum(mask&(trigger==0)&(a[:,0]==0)&(a[:,1]==1))),
                    oracle_same_calls=int(a[mask,0].sum()+sum(sorted(gain,reverse=True)[:calls])),
                    random_same_calls_expected=float(a[mask,0].sum()+gain.mean()*calls),
                    by_layout=[[int(success[mask&(groups==g)].sum()),int(trigger[mask&(groups==g)].sum()),int((mask&(groups==g)).sum())]for g in range(10)])
            stat[k]=rec
        result[name]=dict(n=N,always_continue=int(a[mask,0].sum()),always_retry=int(a[mask,1].sum()),oracle=int(a[mask].max(1).sum()),possible_gains=int(np.sum(mask&(a[:,1]>a[:,0]))),possible_harms=int(np.sum(mask&(a[:,1]<a[:,0]))),arms=stat)
    (root/'placement_results.json').write_text(json.dumps(dict(groups=result,live_deployed=deployed),indent=2))
if __name__=='__main__':evaluate(Path(sys.argv[1]))
