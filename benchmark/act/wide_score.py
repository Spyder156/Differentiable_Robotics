"""Audit independent open/continue choices, completed versus censored durations and actual goals."""
from collections import defaultdict
from pathlib import Path
import csv,hashlib,json,time
import numpy as np
from score import DEFAULT,read,sha,save

def deterministic_digest(checkpoint):
    import torch
    state=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)['state']
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):
        if name.startswith(('prior.','ref.','route_')):continue
        digest.update(name.encode());digest.update(value.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()

def describe(gaps):
    a=np.asarray(gaps)
    return dict(n=len(gaps),quantiles_0_10_50_90_100=np.quantile(a,[0,.1,.5,.9,1]).tolist() if len(a) else None,
                le5=int((a<=5).sum()),ge40=int((a>=40).sum()))

def verify(root):
    w=root/'wide';lock=read(w/'weight_lock.json');cases={x['id']:x for x in read(w/'roster.json')['cases']}
    methods=lock['ordered'];rows=[];counts={};outcome=defaultdict(dict);initial=defaultdict(set);digests={}
    assert lock['roster']==sha(w/'roster.json') and lock['protocol']==sha(w/'protocol.json')
    for method in methods:
        completed=[];tails=[];unfinished=[];full_caps=0;call_count=controls=0;examples={}
        for cid,c in cases.items():
            p=w/'runs/held'/method/(cid+'.npz');r=read(p.with_suffix('.json'));ch=sha(p)
            assert r['raw_sha256']==ch and r['checkpoint_sha256']==lock['weights'][method]
            assert int(all(r['goals']))==r['success'] and r['horizon']==c['horizon']
            initial[cid].add((r['initial_sha256'],r['sensors_sha256']))
            with np.load(p,allow_pickle=False) as data:
                la=data['launch'];n=len(data['action']);assert n==r['controls'] and len(la)==r['plans'] and la[0]==0
                assert len(data['realq'])==n and np.array_equal(np.flatnonzero(data['renew']),la)
                widths=np.diff(np.r_[la,n]).astype(int);completed.extend(widths[:-1].tolist());tails.append(int(widths[-1]))
                if n==c['horizon']:
                    full_caps+=1
                    if method=='geometry_wide':
                        assert len(la)==n//10
                else:unfinished.append(int(c['horizon']//10-len(la)))
                if method=='geometry_wide':assert widths.min()>=1 and widths.max()<=100 and len(la)<=c['horizon']//10
                elif method=='geometry_return':
                    assert widths.max()<=20
                    for block in range(n//60):assert sum((la>=60*block)&(la<60*(block+1)))==6
                else:assert np.array_equal(la,np.arange(0,n,10))
                if cid=='spatial_t00_i25':examples[cid]=dict(openings=la.tolist(),controls=n,success=r['success'])
            call_count+=len(la);controls+=n;outcome[method][cid]=r['success'];digests[str(p.relative_to(w))]=ch
            rows.append(dict(family='act_wide',arm=method,seed=11,step=40000,case_id=cid,success=r['success'],controls=n,plans=len(la),
                             initial_sha256=r['initial_sha256'],sensors_sha256=r['sensors_sha256'],checkpoint_sha256=r['checkpoint_sha256'],raw_sha256=ch))
        counts[method]=dict(solves=sum(outcome[method].values()),n=len(cases),calls_per100=100*call_count/controls,total_calls=call_count,
                            total_controls=controls,complete_interopening=describe(completed),last_observed_suffix=describe(tails),full_horizon=full_caps,
                            early_goal_episodes=len(unfinished),unspent_budget_early=unfinished if method=='geometry_wide' else None,example=examples)
    assert len(initial)==80 and all(len(x)==1 for x in initial.values())
    differences={}
    for ref in methods[:-1]:
        ds={cid:outcome['geometry_wide'][cid]-outcome[ref][cid] for cid in cases}
        groups=defaultdict(list)
        for cid,v in ds.items():groups[(cases[cid]['suite'],cases[cid]['task'])].append(v)
        effects=[np.mean(v) for v in groups.values()]
        ci=np.quantile(np.random.default_rng(441).choice(effects,(10000,40)).mean(1),[.025,.975])
        differences[ref]=dict(wins=sum(v>0 for v in ds.values()),losses=sum(v<0 for v in ds.values()),delta_pp=float(np.mean(effects)*100),task_bootstrap95_pp=(ci*100).tolist())
    source=[]
    for step in read(root/'profiles/budgets.json')['checkpoints']:
        sidecar=w/'models'/f'geometry_wide_{step}.json';meta=read(sidecar);assert sha(sidecar.with_suffix('.pt'))==meta['sha256']
        parent=root/'models'/f'geometry_return_{step}_bc.pt'
        assert sha(parent)==meta['imitation_parent']
        assert deterministic_digest(parent)==deterministic_digest(sidecar.with_suffix('.pt'))==meta['executor_sha256']
        for p in (w/'runs/source'/str(step)).glob('*.json'):
            r=read(p);raw=p.with_suffix('.npz');assert sha(raw)==r['raw_sha256']
            with np.load(raw) as t:
                assert np.array_equal(t['coefficient'],np.full(len(t['launch']),2*r['success']-1))
            source.append((step,r['case_id'],r['success']));digests[str(raw.relative_to(w))]=r['raw_sha256']
        for p in (w/'return'/str(step)).glob('group_*.json'):
            q=read(p);assert q['after']==sha(p.with_suffix('.pt')) and q['conditional_action_drift']==0 and q['component_norms']['route_attention.in_proj_weight']>0
    assert len(source)==120 and len(rows)==320
    with (w/'held.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(w/'scores.json',dict(methods=counts,wide_vs=differences,source_by_step={str(k):sum(x[2] for x in source if x[0]==k) for k in set(x[0] for x in source)},exact_pairs=80))
    save(w/'raw_checksums.json',digests)
    save(w/'verified.json',dict(source=120,held=320,roster_sha=lock['roster'],weights=lock['weights'],scores_sha=sha(w/'scores.json'),
                              csv_sha=sha(w/'held.csv'),tape_manifest_sha=sha(w/'raw_checksums.json'),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
if __name__=='__main__':verify(DEFAULT)
