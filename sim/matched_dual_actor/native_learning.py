"""Quantify the 1,800-to-18,000 update change on exactly the same complete native cases."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODES=('fixed','direct','turn')
REGIMES=('','mature_')


def inference(diff,seed=65821):
    d=np.asarray(diff)
    rng=np.random.default_rng(seed)
    r=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
    return dict(count=len(d),sum_difference=int(d.sum()),percentage_points=100*float(d.mean()),
        task_bootstrap_95_pp=(100*np.quantile(r,[.025,.975])).tolist(),positive_tasks=int((d>0).sum()),negative_tasks=int((d<0).sum()))


def score(h):
    source=h/'matched_dual_native';weights=h/'matched_dual_actor'
    protocol=json.loads((source/'protocol.json').read_text())
    cases=[r for r in protocol['cases'] if r['init']==12]
    assert len(cases)==40
    files={(r['id'],n,m):source/'trials'/(n+m+'_11')/(r['id']+'.npz') for r in cases for n in REGIMES for m in MODES}
    if not all(p.is_file() for p in files.values()):
        raise SystemExit(f'{sum(p.is_file() for p in files.values())}/240 matching runs are available')
    frozen={(n,m):json.loads((weights/('mature'if n else '')/'models'/(m+'_11.json')).read_text())['sha256']
            for n in REGIMES for m in MODES}
    rows=[]
    for case in cases:
        results={};common=None
        for n in REGIMES:
            for m in MODES:
                p=files[case['id'],n,m];tag=n+m
                with np.load(p,allow_pickle=False) as trial:
                    t=int(trial['steps']);launch=trial['launch'];act=trial['a'];prop=trial['proposal']
                    assert str(trial['weight_sha256'])==frozen[n,m] and str(trial['id'])==case['id']
                    start=tuple(trial['start'].astype(str).tolist())
                    if common is None:common=start
                    assert common==start
                    idx=np.searchsorted(launch,np.arange(t),side='right')-1
                    assert np.array_equal(act,prop[idx,np.arange(t)-launch[idx]])
                    second=[]
                    for phase in range(0,t-19,20):
                        ix=launch[(launch>=phase)&(launch<phase+20)]-phase
                        assert len(ix)==2 and ix[0]==0 and 5<=ix[1]<=15
                        if m=='fixed':assert ix[1]==10
                        second.append(int(ix[1]))
                    results[tag]=dict(goal=int(trial['success']),steps=t,plans=len(launch),complete_blocks=len(second),
                                      split_counts=np.bincount(second,minlength=16)[5:16].tolist())
        rows.append(dict(case=case,start=list(common),results=results))
    metrics={}
    for name,group in [('all40',rows),('familiar',[r for r in rows if r['case']['suite']!='10']),
                       ('withheld_long',[r for r in rows if r['case']['suite']=='10'])]:
        a={n+m:np.array([r['results'][n+m]['goal']for r in group]) for m in MODES for n in REGIMES}
        counts={k:int(v.sum()) for k,v in a.items()}
        differences={m:inference(a['mature_'+m]-a[m]) for m in MODES}
        interactions={other:inference((a['mature_turn']-a['mature_'+other])-(a['turn']-a[other])) for other in ('fixed','direct')}
        metrics[name]=dict(n=len(group),goals=counts,training_gain=differences,
                           change_in_turn_minus_other_advantage=interactions)
    out=dict(protocol_sha256=hashlib.sha256((source/'protocol.json').read_bytes()).hexdigest(),
        methodology='One shared initialization and one fitted motor seed per task in each arm. Differences pair all six policies within the same instruction and verified four-field initial state. Bootstrap resamples named tasks; no inference over seeds or multiple starts.',
        outcomes=metrics,weights={n+m:v for (n,m),v in frozen.items()},rows=rows)
    (weights/'native_training_gain.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('hdd',type=Path);score(a.parse_args().hdd)
