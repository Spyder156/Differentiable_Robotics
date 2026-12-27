"""Separate cross-scene uncertainty ranking from response to a matched physical displacement."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def ranks(x):
    return rankdata(x, axis=-1)


def correlation(x, y):
    a=ranks(x);b=ranks(y)
    a-=a.mean(axis=-1,keepdims=True);b-=b.mean(axis=-1,keepdims=True)
    n=np.sqrt(np.sum(a*a,axis=-1)*np.sum(b*b,axis=-1))
    return np.divide(np.sum(a*b,axis=-1),n,out=np.full_like(n,np.nan),where=n>0)


def clean(x):
    return float(x) if np.isfinite(x) else None


def summarize(x,y,tasks):
    names,counts=np.unique(tasks,return_counts=True)
    assert np.all(counts==counts[0])
    groups=np.array([np.flatnonzero(tasks==t) for t in names])
    draw=np.random.default_rng(170337).integers(len(names),size=(5000,len(names)))
    ix=groups[draw].reshape(len(draw),-1)
    boot=correlation(x[ix],y[ix])
    valid=boot[np.isfinite(boot)]
    return dict(spearman=clean(correlation(x,y)),task_interval=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,
                usable_draws=len(valid),tasks=len(names),starts=len(x))


def run(folder):
    p=json.loads((folder/'protocol.json').read_text());cases=p['forks']['test']
    if not (folder/'redraw.complete').is_file():raise ValueError('Incomplete repeated proposals')
    banks={};tasks=np.array([f"{c['suite']}_{c['task']}" for c in cases]);keys=[]
    for scene in ('issued','natural','moved'):
        values=[];uncertainties=[]
        for c in cases:
            key='{suite}_t{task:02}_i{init:02}'.format(**c)
            with np.load(folder/'draws'/(key+'_'+scene+'.npz')) as f:
                cmd=f['cmd'].astype(np.float64);assert cmd.shape[0]==32
                trace=f['corrected'][0].astype(np.float64)
                # Draw zero supplies the one-pass score. Draws one through 31 independently
                # estimate the average coordinate variance of the real continuous control.
                variance=cmd[1:,:,:6].var(0,ddof=1).mean(1)
                uncertainty=np.cumsum(variance)/np.arange(1,len(variance)+1)
                values.append(trace);uncertainties.append(uncertainty)
            if scene=='issued':keys.append(key)
        banks[scene]=np.array(values),np.array(uncertainties)
    results={}
    for k,(x,y) in banks.items():
        # Ten cumulative prefixes per state are dependent, so do not pool them.
        results[k]={str(h):summarize(x[:,h-1],y[:,h-1],tasks) for h in (1,5,10)}
    diff_score=banks['moved'][0]-banks['natural'][0];diff_uncert=banks['moved'][1]-banks['natural'][1]
    delta={str(h):summarize(diff_score[:,h-1],diff_uncert[:,h-1],tasks) for h in (1,5,10)}
    receipts=[]
    for i,key in enumerate(keys):
        receipts.append(dict(key=key,task=str(tasks[i]),score_delta=diff_score[i].tolist(),variance_delta=diff_uncert[i].tolist()))
    out=dict(scope='Secondary, after the first descriptive correlations. Across scenes and within matched scene differences answer different questions. Independent draw means 31 fresh model-noise samples of a deterministic simulator observation. Target displacement can change a plan disagreement without changing task success.',across=results,change_after_displacement=delta,cases=receipts)
    tmp=folder/'uncertainty_audit.part';tmp.write_text(json.dumps(out,indent=2,allow_nan=False));tmp.replace(folder/'uncertainty_audit.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);run(p.parse_args().folder)
