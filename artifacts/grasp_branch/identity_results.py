"""Evaluate both instructions at identical held-out native states."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def interval(diff, groups):
    means=np.array([diff[groups==g].mean() for g in np.unique(groups)])
    draws=np.random.default_rng(2430).choice(means,(10000,len(means))).mean(1)
    return [float(means.mean()),*np.quantile(draws,[.025,.975]).tolist()]


def collect(root):
    lock=read(root/'seal.json')
    rows=lock['rows']
    ids=[r['id'] for r in rows]
    groups=np.array([r['group'] for r in rows])
    policies={k:np.array(bits,bool) for k,bits in lock['policies'].items()}
    policies_secondary=set()
    for folder in ['matched_ranking','pixel_to_turn']:
        for path in sorted((root/folder).glob('*_b50.jsonl')):
            choices=[json.loads(s) for s in path.read_text().splitlines()]
            key=folder+'/'+path.stem.replace('_b50','')
            by_id={r['id']:r for r in choices}
            assert set(by_id)==set(ids)
            policies[key]=np.array([by_id[s]['replan'] for s in ids],bool)
            policies_secondary.add(key)
    final={}
    prefixes=sorted({s.rsplit('_',1)[0] for s in ids})
    pairs=np.array([[ids.index(uid+'_'+color) for color in ('white','red')] for uid in prefixes])
    for executor in ['native','visual']:
        forks={uid:read(root/executor/(uid+'.json')) for uid in prefixes}
        c=[];r=[]
        for uid in ids:
            prefix,color=uid.rsplit('_',1)
            fork=forks[prefix]
            assert fork['states_verified']==3 and fork['verified_fork']==read(root/'private'/(prefix+'.json'))['digest']
            assert len(fork['success'])==3 and all(len(x)==2 for x in fork['success'])
            j=['white','red'].index(color)
            c.append(int(fork['success'][0][j]))
            r.append(int(fork['success'][1+j][j]))
        c=np.asarray(c);r=np.asarray(r)
        delta=r-c
        scores={};selected={}
        for key,bits in policies.items():
            y=np.where(bits,r,c);selected[key]=y
            scores[key]=dict(success=int(y.sum()),retries=int(bits.sum()),both_goals=int(y[pairs].all(1).sum()),
                             switched_with_goal=int(np.any(np.diff(bits[pairs],axis=1),axis=1).sum()),
                             gain_vs_random=interval(y-(c+bits.mean()*delta),groups),
                             expected_random=float((c+bits.mean()*delta).sum()),secondary=key in policies_secondary)
        comparisons={}
        for key,y in selected.items():
            if key.endswith('_exact48'): continue
            comparisons[key]={k:interval(y-selected[k],groups) for k in
                              ['none_value_proprio','relation_value_both','relation_detached_both','raw_geometry_both']}
        final[executor]=dict(continue_success=int(c.sum()),retry_success=int(r.sum()),upper_bound=int(np.maximum(c,r).sum()),
                            reactive_pairs=int((delta[pairs].prod(1)<0).sum()),benefit=int((delta>0).sum()),
                            harm=int((delta<0).sum()),results=scores,pairwise=comparisons)
    for uid in prefixes:
        assert read(root/'visual'/(uid+'.json'))['success'][0]==read(root/'native'/(uid+'.json'))['success'][0]
    return final


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    args=p.parse_args()
    (args.root/'results.json').write_text(json.dumps(collect(args.root),indent=2))
