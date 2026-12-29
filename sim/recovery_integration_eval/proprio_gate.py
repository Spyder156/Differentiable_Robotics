"""A precommitted causal finger/wrist comparator on the two native decision opportunities."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import argparse
import numpy as np
from common import read,save,digest,paired

FAMILIES={'act_query':('early_refresh','late_refresh'),'reference_retry':('early_retry','late_retry')}
REG=(1,10,100,1000)


def observed(q,p):
    fingers=1000*np.abs(q[:,6:8].astype('d'))
    aperture=fingers.sum(1);z=1000*q[:,2].astype('d');positive=p[:,6]>0
    a=aperture[-1]
    return np.asarray([a,aperture[-5]-a,aperture[-9]-a,aperture[-17]-a,np.ptp(aperture[-9:]),
                   abs(fingers[-1,0]-fingers[-1,1]),z[-1]-z[-5],z[-1]-z[-9],z[-1]-z[-17],
                   positive[-4:].mean(),positive[-16:].mean(),float(positive[-1])])


def sensor(root,s):
    reg=read(root/'native/protocol.json')
    ids=[r for r in reg['rows'] if r['split']==s]
    x=np.zeros((len(ids),2,12));av=np.zeros((len(ids),2),bool);src={}
    for i,r in enumerate(ids):
        id=r['id']
        p=root/'native'/s/('branches' if s=='source' else 'observations')/(id+('_carry.npz' if s=='source' else '.npz'))
        with np.load(p) as data:
            q=data['q'];prev=data['prev'];ticks=data['ticks'];assert len(prev)==len(q) and np.array_equal(ticks[:len(q)],np.arange(len(q)))
            for j,stage in enumerate(('early','late')):
                t=int(data[stage]);av[i,j]=0<=t<len(q)
                if av[i,j]:
                    ix=np.maximum(0,np.arange(t-19,t+1));x[i,j]=observed(q[ix],prev[ix])
                    # A suffix alteration after the opportunity cannot change any projector input.
                    assert np.array_equal(x[i,j],observed(q[:t+1][ix],prev[:t+1][ix]))
        src[id]=digest(p)
    return ids,x,av,src


def ridge(x,y,lam):
    if not len(x):
        return dict(mean=[0.]*12,sd=[1.]*12,w=[0.]*12,b=0.)
    mu=x.mean(0);sd=x.std(0).clip(.001);u=(x-mu)/sd;center=y.mean()
    w=np.linalg.solve(u.T@u+lam*np.eye(u.shape[1]),u.T@(y-center))
    return dict(mean=mu.tolist(),sd=sd.tolist(),w=w.tolist(),b=float(center))


def value(m,x):
    return ((x-m['mean'])/m['sd'])@m['w']+m['b']


def fit(x,av,y,lam):
    l=av[:,1];late=ridge(x[l,1],(y[:,2]-y[:,0])[l],lam)
    later=np.where(l & (value(late,x[:,1])>0),y[:,2],y[:,0]);e=av[:,0]
    return dict(late=late,early=ridge(x[e,0],(y[:,1]-later)[e],lam))


def predict(m,x,av):
    e=value(m['early'],x[:,0]);l=value(m['late'],x[:,1])
    return np.where(av[:,0] & (e>0),1,np.where(av[:,1] & (l>0),2,0)),e,l


def train(root):
    out=root/'analysis/proprio';rows=read(root/'analysis/native_source_cases.json');by={r['id']:r for r in rows}
    ids,x,av,src=sensor(root,'source');groups=np.array([r['init'] for r in ids]);assert set(groups)=={28,31}
    models={};checks={}
    for family,arms in FAMILIES.items():
        y=np.array([[by[r['id']]['arms'][arm]['success'] for arm in ('carry',*arms)] for r in ids],dtype=float)
        folds={}
        for lam in REG:
            scores={}
            for layout in (28,31):
                train=groups!=layout;held=~train
                m=fit(x[train],av[train],y[train],lam);a,_,_=predict(m,x[held],av[held])
                scores[layout]=dict(goals=int(y[held][np.arange(held.sum()),a].sum()),choices=np.bincount(a,minlength=3).tolist())
            folds[lam]=scores
        best=max(REG,key=lambda k:(sum(g['goals'] for g in folds[k].values()),k))
        models[family]=dict(ridge=best,model=fit(x,av,y,best));checks[family]=folds
    dest=out/'weights.json';pack=dict(protocol=digest(out/'protocol.json'),code=digest(Path(__file__)),source_digests=src,folds=checks,models=models)
    save(dest,pack);print(digest(dest),{k:v['ridge'] for k,v in models.items()})


def infer(root):
    out=root/'analysis/proprio';w=read(out/'weights.json');assert w['protocol']==digest(out/'protocol.json')
    ids,x,av,src=sensor(root,'test');assert len(ids)==90 and len({r['id'] for r in ids})==90
    rows={r['id']:{'available':av[j].tolist()} for j,r in enumerate(ids)}
    for fam,arms in FAMILIES.items():
        choice,e,l=predict(w['models'][fam]['model'],x,av)
        for j,r in enumerate(ids):rows[r['id']][fam]=dict(choice=('carry',*arms)[choice[j]],early=float(e[j]),late=float(l[j]))
    decision=out/'decisions.json';save(decision,dict(rows=rows,source_weights=digest(out/'weights.json'),input_sha=src))
    p=out/'decision_lock.json';sealed=dict(decisions=digest(decision),cases=len(ids),uses_test_returns=False)
    if p.exists():
        prior=read(p);assert all(prior[k]==v for k,v in sealed.items())
    else:
        sealed['sealed_utc']=datetime.now(timezone.utc).isoformat();save(p,sealed)
    print(digest(p), {f:dict(Counter(x[f]['choice'] for x in rows.values())) for f in FAMILIES})


def score(root):
    out=root/'analysis/proprio';lock=read(out/'decision_lock.json');assert lock['decisions']==digest(out/'decisions.json')
    choice=read(out/'decisions.json')['rows'];fresh=read(root/'analysis/native_test_cases.json');assert set(choice)=={r['id'] for r in fresh}
    source=read(root/'analysis/source_rules.json')['policy'];total={}
    for fam,arms in FAMILIES.items():
        output={}
        for group,rows in [('all',fresh),('represented',[r for r in fresh if not r['heldout']]),('withheld',[r for r in fresh if r['heldout']])]:
            ac=[choice[r['id']][fam]['choice'] for r in rows];ours=[r['arms'][a] for r,a in zip(rows,ac)]
            policies={p:[r['gates'][fam][p] for r in rows] for p in ('signed','direct','age','blind_signed')}
            policies.update(carry=['carry']*len(rows),source_constant=[source[fam]['global_rule']['choice']]*len(rows))
            output[group]=dict(choices=dict(Counter(ac)),total_motor_calls=sum(v['calls'] for v in ours),controls=sum(v['steps'] for v in ours),
                elective=sum(v['candidate_realized'] for v in ours),paired={p:dict(**paired([v['success'] for v in ours],
                [r['arms'][a]['success'] for r,a in zip(rows,vv)],[r['task'] for r in rows]),decision_disagreements=sum(a!=b for a,b in zip(ac,vv))) for p,vv in policies.items()})
        total[fam]=output
    save(out/'scores.json',dict(decision_lock=digest(out/'decision_lock.json'),test_branches=digest(root/'analysis/native_test.json'),result=total))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('command',choices=['train','infer','score']);a=p.parse_args();globals()[a.command](a.root)
