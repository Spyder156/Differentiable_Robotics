"""Does geometric evidence from an issued plan complement later observed motion?"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from read_returns import fit,summarize


def trace(profile,k,motion):
    p=np.maximum(np.asarray(profile,dtype=np.float32),1e-8)
    return np.r_[np.log(p/p[0]),np.log(p[0]),k/10,np.log1p(motion)].astype(np.float32)


def main(root):
    rows=[]
    for p in sorted((root/'features').glob('*.npz')):
        with np.load(p) as f:r={k:f[k] for k in f.files}
        for k in ('part','key','task'):r[k]=str(r[k])
        rows.append(r)
    assert len(rows)==112
    base=json.loads((root/'readers.json').read_text())
    y=np.stack([r['success'] for r in rows]).astype(float);part=np.array([r['part'] for r in rows]);src=part=='train';test=part=='test';ix=np.arange(len(rows))
    prior=np.stack([trace(r['issued_profile'],r['clock'],r['issued_motion']) for r in rows])
    xt=(prior-prior[src].mean(0))/np.maximum(prior[src].std(0),.05)
    xt=np.c_[np.ones(len(xt)),xt]
    weight=np.linalg.solve(xt[src].T@xt[src]+3*np.eye(xt.shape[1]),xt[src].T@(y[src,1]-y[src,0]))
    scores={'plan_only':xt@weight};choices={};thresholds={}
    combined=[dict(r,language=np.r_[r['language'],p]) for r,p in zip(rows,prior)]
    for kind in ('direct','signed','forecast_direct','forecast_signed'):
        scores['fusion_'+kind]=np.mean([fit(combined,'straight',kind,seed,root/'fusion_mixers') for seed in (11,22,33)],axis=0)
        scores['vision_'+kind]=np.mean(base['score']['straight_'+kind],axis=0)
    for name,s in scores.items():choices[name],thresholds[name]=summarize(rows,s)
    results={name:dict(success=int(y[ix,a.astype(int)][test].sum()),early=int(a[test].sum()),n=int(test.sum())) for name,a in choices.items()}
    contrasts={};tasks=np.array([r['task'] for r in rows])
    for a,b in [('fusion_signed','vision_signed'),('fusion_direct','vision_direct'),('fusion_signed','fusion_direct'),('fusion_forecast_signed','fusion_forecast_direct'),('fusion_signed','plan_only')]:
        d=y[ix,choices[a].astype(int)]-y[ix,choices[b].astype(int)]
        group=np.array([d[test&(tasks==task)].mean() for task in np.unique(tasks[test])])
        draw=np.random.default_rng(875).integers(len(group),size=(16000,len(group)))
        contrasts[a+'_minus_'+b]=dict(delta=float(d[test].mean()),interval=np.quantile(group[draw].mean(1),[.025,.975]).tolist())
    payload=dict(feature='Thirteen at-issuance variables: ten log prefix profiles relative to prefix one, log first magnitude, horizon/10, log1p command motion. These are available before the later observation in both physical futures.',
                 results=results,contrasts=contrasts,thresholds=thresholds,score={k:v.tolist() for k,v in scores.items()},
                 plan_ridge=dict(weight=weight.tolist(),mean=prior[src].mean(0).tolist(),sd=np.maximum(prior[src].std(0),.05).tolist()))
    tmp=root/'fusion.part';tmp.write_text(json.dumps(payload,indent=2,allow_nan=False));tmp.replace(root/'fusion.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(1);main(a.root)
