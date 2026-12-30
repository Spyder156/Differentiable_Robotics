"""Verify actual free-running command paths, denominator matching and call-normalized goals."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from protocol import ROOT,WAVES,digest,record
from grade import interval


def trace(path,job,lock):
    with np.load(path) as z:
        assert str(z['id'])==job['case']['id'] and str(z['study'])==job['tag'] and str(z['lock'])==lock
        n=int(z['steps']);calls=z['launch'];paid=len(calls);p=z['proposal'];a=z['a'];tick=np.arange(n)
        assert a.shape==(n,7) and p.shape==(paid,20,7) and int(z['issued'])==paid
        assert calls[0]==0 and np.all((np.diff(calls)>=3)&(np.diff(calls)<=20)) and n-1-calls[-1]<20
        idx=np.searchsorted(calls,tick,side='right')-1
        assert np.array_equal(a,p[idx,tick-calls[idx]]) and np.array_equal(z['prev'][1:],a[:-1])
        assert not np.any(z['prev'][0]) and not np.any(np.abs(a)>1) and np.all(np.abs(a[:,-1])==1)
        assert np.array_equal(z['age'],tick-calls[idx])
        if job['tag']=='fixed10':assert np.array_equal(calls,np.arange(0,n,10))
        elif job['donor']:
            gaps=np.resize(job['donor'],paid)
            assert np.array_equal(np.diff(calls),gaps[:-1]) and n<=calls[-1]+gaps[-1]
        else:
            age=z['pre_age'];u=z['utility'];eligible=(age>=3)&(age<20)
            assert np.isfinite(u[eligible]).all() and np.isnan(u[~eligible]).all()
            intended=(age>=20)|(eligible&(u>float(z['threshold'])));intended[0]=True
            assert np.array_equal(calls,np.flatnonzero(intended))
            if 'candidate_ticks' in z:
                ct=z['candidate_ticks'];assert np.array_equal(ct,np.flatnonzero(eligible))
                assert z['candidate_points'].shape==(len(ct),3,96) and z['candidate_axis'].shape==(len(ct),96)
                assert np.allclose(z['candidate_replay'],u[ct],rtol=0,atol=3e-5)
        goal=int(z['success']);assert goal==int(z['clauses'][-1].all())
        targets=z['terminals'].astype(int)
        grasp=z['grasp'][:,targets]
        physical=dict(has_named_free_target=bool(len(targets)),finger_contact=bool(z['finger'][:,targets].any()),
                      bilateral_grasp=bool(grasp.any()),held_lift_25mm=bool((grasp&(z['rise'][:,targets]>.025)).any()))
        return dict(physical=physical,id=job['case']['id'],suite=job['case']['suite'],task=job['case']['task'],layout=job['case']['init'],
            tag=job['tag'],goal=goal,calls=paid,steps=n,intervals=np.diff(calls).tolist(),start=z['start'].tolist(),pub=digest(path))


def profile(rs):
    gaps=[g for r in rs for g in r['intervals']]
    physical={k:sum(r['physical'][k] for r in rs) for k in rs[0]['physical']}
    return dict(n=len(rs),physical=physical,goals=sum(r['goal'] for r in rs),calls=sum(r['calls'] for r in rs),steps=sum(r['steps'] for r in rs),
        average_calls=float(np.mean([r['calls'] for r in rs])),calls_per_100=100*sum(r['calls'] for r in rs)/sum(r['steps'] for r in rs),
        interval_mean=float(np.mean(gaps)) if gaps else None,interval_median=float(np.median(gaps)) if gaps else None,
        interval_histogram=dict(zip(*[a.tolist() for a in np.unique(gaps,return_counts=True)])))


def same_cost(rs):
    calls=np.array([r['calls'] for r in rs]);goal=np.array([r['goal'] for r in rs])
    caps=np.arange(calls.max()+1)
    expected=np.minimum(caps[:,None],calls).mean(1)
    success=((calls<=caps[:,None])*goal).mean(1)
    return {str(c):float(np.interp(c,expected,success)) for c in (4,8,12,16,20) if c<=expected[-1]}


def comparison(x,y,keys):
    aa=[x[k] for k in keys];bb=[y[k] for k in keys]
    aligned=[a['start']==b['start'] for a,b in zip(aa,bb)]
    label=[r['suite']+'/'+str(r['task']) for r in aa]
    delta=np.array([a['goal']-b['goal'] for a,b in zip(aa,bb)])
    supported=[i for i,(a,b) in enumerate(zip(aa,bb)) if a['physical']['has_named_free_target'] and b['physical']['has_named_free_target']]
    stages={}
    for k in ('finger_contact','bilateral_grasp','held_lift_25mm'):
        outcomes=np.array([(aa[i]['physical'][k],bb[i]['physical'][k]) for i in supported],dtype=int).reshape(-1,2)
        sd=outcomes[:,0]-outcomes[:,1]
        stages[k]=dict(supported=len(sd),left=int(outcomes[:,0].sum()),right=int(outcomes[:,1].sum()),
                       gained=int((sd>0).sum()),lost=int((sd<0).sum()),interval_pp=interval(sd,[label[i] for i in supported]))
    return dict(physical_stages=stages,n=len(keys),instructions=len(set(label)),reset_exact=sum(aligned),left=profile(aa),right=profile(bb),
        paired_gains=int((delta>0).sum()),paired_losses=int((delta<0).sum()),diff_pp=100*float(delta.mean()),interval=interval(delta,label),
        left_equal_cost=same_cost(aa),right_equal_cost=same_cost(bb))


def evaluate(progress=False):
    out=ROOT/'native';cfg=json.loads((out/'roster.json').read_text());lock=digest(out/'deployment_lock.json')
    known={d['name']:d for d in (json.loads(line) for line in (out/'transport.jsonl').read_text().splitlines())}
    cases={};group={}
    for job in cfg:
        c=job['case'];cases[c['id']]=c;key=job['tag']+'/'+c['id']+'.npz';path=out/key
        if progress and key not in known:continue
        assert path.is_file(),str(path)
        row=trace(path,job,lock)
        assert known[key]['sha']==row['pub'] and known[key]['size']==path.stat().st_size
        group.setdefault(job['tag'],{})[c['id']]=row
    stats={}
    for tag,rs in group.items():
        if tag=='fixed10':continue
        other=['fixed10']
        if '_turn_' in tag:other.append(tag.replace('_turn_','_direct_'))
        if tag.endswith('_donor'):other.append(tag.removesuffix('_donor'))
        for ref in other:
            if ref not in group:continue
            for level,wave in enumerate(WAVES,1):
                tasks=set(i for ids in WAVES[:level] for i in ids)
                keys=[k for k,c in cases.items() if c['task'] in tasks]
                if not set(keys)<=rs.keys()&group[ref].keys():continue
                bins={k:comparison(rs,group[ref],co) for k,co in {
                    'all':keys,'familiar':[j for j in keys if cases[j]['suite']!='10'],
                    'long':[j for j in keys if cases[j]['suite']=='10']}.items()}
                stats[tag+'_vs_'+ref]=dict(wave=level,**bins)
    dest=out/('progress.json' if progress else 'summary.json')
    record(dest,dict(lock=lock,configured=len(cfg),verified_rows=sum(map(len,group.values())),
                     completed={k:len(v) for k,v in group.items()},comparisons=stats))
    if not progress:record(out/'verified.json',dict(rows=len(cfg),controls=sum(r['steps'] for v in group.values() for r in v.values()),
        plans=sum(r['calls'] for v in group.values() for r in v.values()),transport=digest(out/'transport.jsonl'),
        summary=digest(dest),lock=lock))
    from prefix_audit import audit
    audit(out)
    from equivalent import audit as repeats
    repeats()
    print(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--progress',action='store_true');evaluate(p.parse_args().progress)
