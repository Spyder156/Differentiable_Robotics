"""Evaluate first-order transfer and a direct inverse model on new motor controls."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from action_frame import camera, encode, frame, load_source, measure

# In the source bank the second action closes the fingers rather than translating.
CARDINAL=[0,2,3,4,5]
AXES=np.array([[1,0],[-1,0],[0,1],[0,-1]],dtype=np.float64)
NEIGHBORS=[1,4,16,64,240]
SHRINKAGES=[.05,.25,1.]


def write(p,v):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(v,indent=1,allow_nan=False));tmp.replace(p)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def tangent(effects):
    j=np.stack([(effects[...,1,:]-effects[...,2,:])*.5,(effects[...,3,:]-effects[...,4,:])*.5],axis=-2)
    return effects[...,0,:],j


def distances(x,y):
    return np.sum((x[...,None,:]-y[...,None,:,:])**2,axis=-1)


def winners(cost):
    best=cost.min(-1,keepdims=True)
    tied=np.isclose(cost,best,rtol=2e-6,atol=1e-15)
    return tied/tied.sum(-1,keepdims=True)


def accuracy(probs):
    return np.diagonal(probs,axis1=-2,axis2=-1).mean(-1)


def jacobian_cost(observed,calibrators,actions):
    base,j=tangent(calibrators)
    expected=base[...,None,:]+actions@j
    return distances(observed,expected)


def inverse_fit(source,shrinkage):
    labels=np.concatenate([np.zeros((1,2)),AXES])
    x=source.reshape(-1,source.shape[-1]); y=np.tile(labels,(len(source),1))
    mu=x.mean(0);x=x-mu
    gram=x.T@x/len(x)
    w=np.linalg.solve(gram+shrinkage*np.trace(gram)/len(gram)*np.eye(len(gram)),x.T@y/len(x))
    return mu,w


def inverse_cost(observed,fit,actions):
    mu,w=fit
    return distances((observed-mu)@w,actions)


def evaluation(cost,physical,initial,actions,hold):
    p=winners(cost)
    xyz=physical[:,:3]*1000
    dd=np.linalg.norm(xyz[:,None]-xyz[None],axis=2)
    an=np.arctan2(actions[:,1],actions[:,0]);err=np.degrees(np.arccos(np.clip(np.cos(an[:,None]-an[None]),-1,1)))
    radii=np.linalg.norm(actions,axis=-1);rr=np.isclose(radii[:,None],radii[None],rtol=1e-5)
    return dict(exact=float(accuracy(p)),correct_direction=float((p*np.isclose(err,0,atol=.001)).sum(1).mean()),
                mean_degrees=float((p*err).sum(1).mean()),correct_radius=float((p*rr).sum(1).mean()),
                mean_tip_error_mm=float((p*dd).sum(1).mean()),within_3mm=float((p*(dd<=3)).sum(1).mean()),
                initial_error_mm=float(np.linalg.norm(initial[:3]*1000-xyz,axis=1).mean()),
                hold_error_mm=float(np.linalg.norm(hold[:3]*1000-xyz,axis=1).mean()),
                choices=p.argmax(1).tolist(),n_tied=int((p.max(1)<1).sum()))


def task_summary(rows):
    tasks=sorted({r['task'] for r in rows});draw=np.random.default_rng(49118).integers(len(tasks),size=(10000,len(tasks)))
    metrics=['exact','correct_direction','mean_degrees','correct_radius','mean_tip_error_mm','within_3mm','initial_error_mm','hold_error_mm']
    def estimate(x):return dict(mean=float(x.mean()),interval=np.quantile(x[draw].mean(1),[.025,.975]).tolist(),per_task=x.tolist())
    return {k:estimate(np.array([np.mean([r[k] for r in rows if r['task']==t]) for t in tasks])) for k in metrics}


def main(root, train):
    plan=json.loads((root/'protocol.json').read_text());src=json.loads((train/'counterfactual/protocol.json').read_text())['rows']
    # Fit before even waiting for target features. The target read cannot affect any
    # of the source-validation choices or weights captured in the per-model lock below.
    train_split={s:load_source(train,[r for r in src if r['split']==s]) for s in ('train','validation')}
    out=root/'results';out.mkdir(exist_ok=True)
    for name in ('raw','guarded_prediction','guarded_straight'):
        for seed in ((11,) if name=='raw' else (11,22,33)):
            dest=out/f'{name}_{seed}.json'
            if dest.exists():continue
            net=camera(train,name,seed)
            su,sv=[measure(net,train_split[k]).astype(np.float64) for k in ('train','validation')]
            tr=su.sum(2)[:,CARDINAL];val=sv.sum(2)[:,CARDINAL]
            raw_starts=[encode(net,train_split[k][0]).astype(np.float64) for k in ('train','validation')]
            sd=raw_starts[0].std(0).clip(.001)
            order=np.argsort(distances(raw_starts[1]/sd,raw_starts[0]/sd),axis=1)
            transforms=[frame(su,z).astype(np.float64) for z in SHRINKAGES]
            def transformed(x,w):return x if w is None else x@w
            def fit(w):
                trm=transformed(tr,w);vam=transformed(val,w)
                scores=[]
                for k in NEIGHBORS:
                    cal=trm[order[:,:k]].mean(1)
                    scores.append(float(accuracy(winners(jacobian_cost(vam[:,1:],cal,AXES))).mean()))
                return scores
            grids=[fit(w) for w in transforms];ixw=int(np.argmax(np.max(grids,axis=1)))
            choices={};fits={}
            for metric,w in [('euclidean',None),('action',transforms[ixw])]:
                trm=transformed(tr,w);vam=transformed(val,w);grid=fit(w);k=NEIGHBORS[int(np.argmax(grid))]
                rsh=[.001,.01,.1,1.];rfit=[inverse_fit(trm,l) for l in rsh]
                v=[float(accuracy(winners(inverse_cost(vam[:,1:],f,AXES))).mean()) for f in rfit];ri=int(np.argmax(v))
                choices[metric]=dict(neighbors=k,validation=grid,selected_inverse=rsh[ri],inverse_validation=v)
                fits[metric]=(w,trm,k,rfit[ri])
            source=dict(code=sha(Path(__file__)),protocol=sha(root/'protocol.json'),shrink=SHRINKAGES[ixw],source_grid=grids,choices=choices)
            lock=out/f'{name}_{seed}.source'
            if lock.exists() and json.loads(lock.read_text())!=source:raise ValueError('Different source fit')
            write(lock,source)
            while not (root/'features.complete').exists():time.sleep(10)
            cases=plan['cases'];results={}
            for r in cases:
                with np.load(root/'features'/(r['key']+'.npz')) as f:
                    start=encode(net,f['start'][None])[0];target=encode(net,f['targets'][:,1])
                    effect=(target-start).astype(np.float64);actions=f['actions'][5:,:2].astype(np.float64)/.18
                    q=f['future_q'][5:,1];initial=f['q'];hold=f['future_q'][0,1];goal=effect[5:]
                ix=np.argsort(((raw_starts[0]-start)**2/sd**2).sum(1))
                series={'uniform':np.zeros((16,16))}
                for metric,(w,t,k,inv) in fits.items():
                    g=transformed(goal,w)
                    for label,cal in [('pooled',t.mean(0)),('local',t[ix[:k]].mean(0)),('privileged',transformed(effect[:5],w))]:
                        series[metric+'_'+label]=jacobian_cost(g,cal,actions)
                    series[metric+'_inverse']=inverse_cost(g,inv,actions)
                for key,cost in series.items():
                    row=evaluation(cost,q,initial,actions,hold);row.update(key=r['key'],task=f"{r['suite']}_{r['task']}",suite=r['suite'])
                    results.setdefault(key,[]).append(row)
            write(dest,dict(model=name,seed=seed,lock=sha(lock),methods={k:task_summary(rs) for k,rs in results.items()},rows=results))
            print(name,seed,{k:round(np.mean([r['exact'] for r in rs]),3) for k,rs in results.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('train',type=Path);a=p.parse_args();torch.set_num_threads(2);main(a.root,a.train)
