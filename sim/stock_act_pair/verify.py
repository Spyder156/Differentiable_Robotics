"""Independent offline archive check, cross-arm controls, and paired scientific summary."""
import argparse,hashlib,itertools,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from data import dump,sha
CASES={(s,t,i) for s,t,i in itertools.product(('spatial','object','goal','10'),(0,4),(24,41))}
EXTRA={(s,t,24) for s in ('spatial','object','goal','10') for t in range(10) if t not in (0,4)}
def grade(root):
    weights={}
    for p in sorted((root/'models').glob('*.json')):
        record=json.loads(p.read_text());w=p.with_suffix('.pt')
        if not w.exists():continue
        assert sha(w)==record['sha256']
        weights[p.stem]=record
    cohort=defaultdict(dict);starts=defaultdict(set)
    for path in sorted((root/'native').glob('*/*.json')):
        r=json.loads(path.read_text());p=path.with_suffix('.npz')
        if not p.exists():continue
        assert r['sha256']==sha(p);model=f"{r['mode']}_{r['seed']}_{r['budget']}"
        assert model in weights and r['checkpoint']==weights[model]['sha256']
        key=(r['suite'],r['task'],r['init']);assert key in CASES or (key in EXTRA and r['budget']==24000 and r['seed'] in (11,22))
        with np.load(p,allow_pickle=False) as a:
            assert a['actions'].shape==(r['n_steps'],7) and a['q'].shape==(r['n_steps'],8)
            assert np.isfinite(a['actions']).all() and set(np.unique(a['actions'][:,-1])).issubset({-1.,1.})
            la=a['launch'];assert la.tolist()==r['launch'] and r['calls']==len(la)
            assert all(np.sum((la>=b)&(la<b+60))==6 for b in range(0,r['n_steps']-59,60))
            if r['schedule']=='fixed':assert np.array_equal(la,np.arange(0,r['n_steps'],10))
        starts[key].add((r['initial'],r['sensors']));cohort[path.parent.name][key]=r
    assert all(len(x)==1 for x in starts.values()),'mismatched initial states/cameras'
    wide={}
    for tag,rows in cohort.items():
        if EXTRA.issubset(rows):
            full={k:x for k,x in rows.items() if k[2]==24}
            assert len(full)==40
            wide[tag]=dict(solved=sum(x['native_goal'] for x in full.values()),n=40,by_suite={s:sum(x['native_goal'] for k,x in full.items() if k[0]==s) for s in ('spatial','object','goal','10')},new32=sum(rows[k]['native_goal'] for k in EXTRA))
    complete={tag:{k:rows[k] for k in CASES} for tag,rows in cohort.items() if CASES.issubset(rows)}
    stats={}
    for tag,rows in complete.items():
        rr=list(rows.values());w=weights[tag.rsplit('_',1)[0]]
        stats[tag]=dict(solved=sum(x['native_goal'] for x in rr),denominator=len(rr),suite={s:sum(x['native_goal'] for x in rr if x['suite']==s) for s in ('spatial','object','goal','10')},calls=sum(x['calls'] for x in rr),controls=sum(x['n_steps'] for x in rr),validation=w['validation'],gpu_seconds=w['training_gpu_seconds'],training_openings=w['training_examples'])
    contrasts=[]
    for seed,budget in sorted({(r['seed'],r['budget']) for rows in complete.values() for r in rows.values()}):
        for a,b in [('mixed/fixed','stock/fixed'),('turn/turn','stock/fixed'),('turn/turn','mixed/fixed'),('turn/turn','turn/fixed')]:
            def tag(i):
                m,s=i.split('/');return f'{m}_{seed}_{budget}_{s}'
            if tag(a) not in complete or tag(b) not in complete:continue
            keys=sorted(CASES);diff=np.array([int(complete[tag(a)][k]['native_goal'])-int(complete[tag(b)][k]['native_goal']) for k in keys])
            # Independent tasks are the sampling units, the two starts stay paired.
            ds=diff.reshape(8,2).mean(1);cg=np.random.default_rng(1187).choice(ds,(10000,8),replace=True).mean(1)
            contrasts.append(dict(seed=seed,steps=budget,condition=a,reference=b,wins=int(sum(diff==1)),losses=int(sum(diff==-1)),paired_pp=float(100*diff.mean()),task_cluster_interval_pp=(100*np.quantile(cg,[.025,.975])).tolist()))
    for seed,step in {(r['seed'],r['step']) for r in weights.values()}:
        m=[x for x in weights.values() if x['seed']==seed and x['step']==step]
        assert len({x['common_init'] for x in m})==1 and len({x['training_minibatch_digest'] for x in m})==1
    out=dict(wide=wide,verified_weights=len(weights),verified_native=sum(len(v) for v in cohort.values()),complete_cohorts=stats,contrasts=contrasts,pending={n:len(v) for n,v in cohort.items() if n not in complete},first_clock_semantics='six real commands opened per complete 60, initial command and capped horizon included')
    dump(root/'results.json',out);return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);o=grade(p.parse_args().root);print(o['verified_weights'],o['verified_native'],list(o['complete_cohorts']))
