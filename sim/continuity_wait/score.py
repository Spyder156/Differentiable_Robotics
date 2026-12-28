"""Replay locked timing choices on independently measured native alternative returns."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from register import ROOT,OUT

KINDS=['never_raw_geometry','wait_raw_geometry','wait_ema_geometry','wait_adaptive_geometry','wait_raw_direct','wait_adaptive_direct']
STAGES=[1,3,5,8]
SEEDS=[11,22,33]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()


def choices(scores):
    positive=scores>0
    return np.where(positive.any(1),positive.argmax(1)+1,4)


def paired(a,b,groups,draws):
    u=np.unique(groups)
    d=a.astype(float)-b.astype(float)
    by=np.array([d[groups==g].mean() for g in u])
    return dict(a_only=int((d>0).sum()),b_only=int((d<0).sum()),delta=float(d.mean()),ci95=np.quantile(by[draws].mean(1),[.025,.975]).tolist())


def table(ids,groups,pay,score_dict,source_best):
    m=len(ids);ii=np.arange(m)
    rng=np.random.default_rng(37181);g=len(np.unique(groups));draws=rng.integers(g,size=(12000,g))
    # Reuse the original study's exogenous alternating allocation, unchanged across timing arms.
    order=sorted(range(m),key=lambda j:hashlib.sha256(('dec29-funded/'+str(ids[j])).encode()).hexdigest())
    funded=np.zeros(m,bool);funded[order[::2]]=True
    cs={f'fixed_{t}':np.full(m,i+1) for i,t in enumerate(STAGES)}
    cs.update({name:choices(v) for name,v in score_dict.items()})
    ret={name:pay[ii,c] for name,c in cs.items()}
    results={};comparisons={}
    for name,c in cs.items():
        if '_ensemble' not in name and not name.startswith('fixed_'):continue
        act=ret[name];fund=pay[ii,np.where(funded,c,0)]
        p=np.bincount(c,minlength=5)[1:]/m
        marginal=pay[:,1:]@p
        results[name]=dict(placed=int(act.sum()),half_funded_placed=int(fund.sum()),retry_hist=np.bincount(c,minlength=5)[1:].tolist(),
            frequency_matched_assignment_expected=float(marginal.sum()),state_dependent_surplus=float((act-marginal).sum()),
            fixed_source_best_difference=paired(act,ret[f'fixed_{source_best}'],groups,draws))
        if not name.startswith('fixed_'):
            results[name]['seed_placed']=[int(ret[name.replace('ensemble',str(seed))].sum()) for seed in SEEDS]
    baseline=['fixed_5','never_raw_geometry_ensemble','wait_raw_geometry_ensemble','wait_ema_geometry_ensemble','wait_adaptive_direct_ensemble']
    for c in baseline:
        key='wait_adaptive_geometry_ensemble'
        a,b=cs[key],cs[c]
        comparisons[c]=dict(full=paired(ret[key],ret[c],groups,draws),half=paired(pay[ii,np.where(funded,a,0)],pay[ii,np.where(funded,b,0)],groups,draws))
    comparisons['raw_wait_vs_never']=paired(ret['wait_raw_geometry_ensemble'],ret['never_raw_geometry_ensemble'],groups,draws)
    return dict(trials=m,initial_states=g,counts=results,paired=comparisons,ceiling_if_retry_everywhere=int(pay[:,1:].max(1).sum()),
        number_timing_sensitive=int(np.ptp(pay[:,1:],axis=1).sum()),always_continue=int(pay[:,0].sum()),source_best_fixed_tick=source_best),cs


def score():
    primary=OUT/'confirm_choices.npz';pilot=OUT/'fresh_choices.npz'
    # The frozen choice file and code/weight hashes are persisted before opening confirm outcomes.
    seal=dict(choices=sha(primary),features=sha(OUT/'confirm.npz'),fits=sha(OUT/'fit/fit.json'),protocol=sha(OUT/'protocol.json'))
    (OUT/'choice_lock.json').write_text(json.dumps(seal,indent=2))
    prior=ROOT/'dec29_path_recovery'
    with np.load(prior/'train.npz') as f:source_best=STAGES[np.argmax(f['r'][:,1:].mean(0))]
    spec=json.loads((OUT/'protocol.json').read_text());meta={c['key']:c for c in spec['cases']}
    byfamily={}
    with np.load(primary) as d:
        ids=d['ids'];scores={k:d[k] for k in d.files if k!='ids'}
        assert list(ids)==[c['key'] for c in spec['cases']]
        pay=[];bases=[]
        for i in ids:
            with np.load(OUT/'outcomes'/(i+'.npz')) as y,np.load(OUT/'features'/(i+'.npz')) as x:
                assert np.array_equal(x['native_hashes'],y['native_hashes'])
                assert y['pay'].shape==(5,) and np.isin(y['pay'],[0,1]).all()
                pay.append(y['pay']);bases.append(meta[i]['init'])
        pay=np.stack(pay)
        byfamily['prospective'],cs=table(ids,np.array(bases),pay,scores,source_best)
        with (OUT/'confirm_trials.csv').open('w') as f:
            wr=csv.writer(f);cols=[k for k in cs if k.endswith('ensemble')]
            wr.writerow(['id','native_init','continue',*[f'placed_retry_{t}' for t in STAGES],*[n+'_tick' for n in cols]])
            for i,k in enumerate(ids):wr.writerow([k,bases[i],*pay[i],*[STAGES[cs[n][i]-1] for n in cols]])
    with np.load(pilot) as d:
        ref=json.loads((prior/'native_matrix.json').read_text());ids=d['ids']
        for tag in ('source_scene','new_task'):
            sel=np.char.startswith(ids,tag);keys=ids[sel]
            p=np.array([ref['outcomes'][k] for k in keys]);g=np.array([ref['meta'][k]['base'] for k in keys])
            byfamily['previous_'+tag],_=table(keys,g,p,{k:d[k][sel] for k in d.files if k!='ids'},source_best)
    (OUT/'results.json').write_text(json.dumps(byfamily,indent=2))
    for key,row in byfamily.items():
        print(key,[(n,v['placed'],v['retry_hist']) for n,v in row['counts'].items()],flush=True)


if __name__=='__main__':score()
