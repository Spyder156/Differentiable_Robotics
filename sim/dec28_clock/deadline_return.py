"""Independent duration-sensitive objective fixed before fork outcomes arrive."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from read_returns import fit,summarize


def main(root):
    features=root/'features'
    rows=[]
    for p in sorted(features.glob('*.npz')):
        with np.load(p) as d:r={k:d[k] for k in d.files}
        for k in ('part','key','task'):r[k]=str(r[k])
        rows.append(r)
    assert len(rows)==112 and sum(r['part']=='test' for r in rows)==48
    success=np.stack([r['success'] for r in rows]);length=np.stack([r['lengths'] for r in rows])
    horizon=np.array([r['horizon'] for r in rows])[:,None]
    if np.any(length>horizon):raise ValueError('Recorded length exceeds the task horizon')
    utility=success*(horizon+1-length)/horizon
    actions={};threshold={}
    for feat in ('dino','prediction','straight'):
        methods=['direct','signed']
        if feat=='straight':methods+=['forecast_direct','forecast_signed']
        for method in methods:
            name=feat+'_'+method
            score=np.mean([fit(rows,feat,method,seed,root/'deadline_mixers',utility=utility) for seed in (11,22,33)],axis=0)
            actions[name],threshold[name]=summarize(rows,score)
    actions.update(late=np.zeros(len(rows),bool),early=np.ones(len(rows),bool),utility_oracle=utility[:,1]>utility[:,0])
    original=json.loads((root/'readers.json').read_text())
    for name in ('straight_signed','straight_direct','straight_forecast_signed','straight_forecast_direct'):
        actions['terminal_'+name]=np.array(original['selection'][name])==1
    part=np.array([r['part'] for r in rows]);t=part=='test';ix=np.arange(len(rows));tasks=np.asarray([r['task'] for r in rows])
    results={};paired={};utilities={n:utility[ix,a.astype(int)] for n,a in actions.items()}
    for k,a in actions.items():
        results[k]=dict(utility=float(utilities[k][t].mean()),n=int(t.sum()),success=int(success[ix,a.astype(int)][t].sum()),early=int(a[t].sum()))
    for name,a,b in [('straight_geometry','straight_signed','straight_direct'),('forecast_geometry','straight_forecast_signed','straight_forecast_direct'),
                     ('reward_signal','straight_signed','terminal_straight_signed')]:
        diff=utilities[a]-utilities[b];task_mean=np.array([diff[t&(tasks==k)].mean() for k in np.unique(tasks[t])])
        ids=np.random.default_rng(22911).integers(len(task_mean),size=(16000,len(task_mean)))
        paired[name]=dict(a=a,b=b,mean=float(diff[t].mean()),interval=np.quantile(task_mean[ids].mean(1),[.025,.975]).tolist())
    payload=dict(objective='Uniformly sample a control deadline between 1 and the original task step limit H. A solve at L controls earns (H+1-L)/H; failure earns zero. Equivalent to integrating success across every allowed deadline.',
                 thresholds=threshold,results=results,paired=paired,source_net_advantages=(utility[:,1]-utility[:,0])[part=='train'].tolist(),
                 ranks={k:v.astype(int).tolist() for k,v in actions.items()})
    tmp=root/'deadline.part';tmp.write_text(json.dumps(payload,indent=2,allow_nan=False));tmp.replace(root/'deadline.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args();torch.set_num_threads(1);main(args.root)
