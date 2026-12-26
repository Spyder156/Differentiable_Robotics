"""Paired task-level intervals, with the same three fitting seeds on either side."""
import argparse,json
from pathlib import Path
import numpy as np


def summarize(root):
    score={}
    for p in sorted((root/'out').glob('*.json')):
        j=json.loads(p.read_text());rows=np.array(j['rows']);key,seed=p.stem.rsplit('_',1);s=score.setdefault(key,{})
        tasks=np.unique(rows[:,1]);s[seed]=np.array([rows[rows[:,1]==t,3:].mean() for t in tasks])
    assert len(score)==12 and all(len(v)==3 for v in score.values())
    arrays={k:np.stack([d[str(s)] for s in (11,22,33)]) for k,d in score.items()}
    rng=np.random.default_rng(27122026);ix=rng.integers(0,10,(10000,10))
    def ci(a):
        a=a.mean(0)
        return {'mean':float(a.mean()),'interval':np.percentile(a[ix].mean(1),[2.5,97.5]).tolist(),'by_task':a.tolist()}
    contrasts={}
    for src in ['raw','ema','inertia']:
        for left,right in [('spatial_128','pooled_128'),('transfer_128','spatial_128'),('transfer_128','transfer_32')]:
            a,b=src+'_'+left,src+'_'+right;contrasts[a+'_minus_'+b]=ci(arrays[a]-arrays[b])
    for src in ['ema','inertia']:
        a,b=src+'_transfer_128','raw_transfer_128';contrasts[a+'_minus_'+b]=ci(arrays[a]-arrays[b])
    result={'metric':'Normalized command MAE, equal weight to each held-out instruction and each episode within instruction; lower is better. Intervals resample the ten tasks.','seeds':[11,22,33],'scores':{k:ci(a) for k,a in arrays.items()},'contrasts':contrasts}
    (root/'summary.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();summarize(a.root)

