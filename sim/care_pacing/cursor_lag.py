"""Measure the consumed-plan cursor at genuine optional renewal opportunities in the original run."""
import numpy as np
from register import ROOT,seal,SEEDS


def measure(seed):
    result={}
    for m in ('uniform','weighted'):
        tag='geom-'+m+str(seed);rows=[];offsets=[];counts=[]
        files=sorted((ROOT/'learned/branches').glob('*_'+tag+'.npz'));assert len(files)==80
        for f in files:
            with np.load(f)as z:
                n=int(z['steps']);tt=np.arange(n);starts=z['launch'];phase=z['phase'];rate=z['advance']
                # Decisions are made before a possible refresh at this tick. The archived `phase`
                # at a refresh is zero for the newly issued plan; restore the real pre-query cursor.
                pi=np.searchsorted(starts,tt,side='left')-1
                pw=np.zeros(n,int);pw[1:]=tt[1:]-starts[pi[1:]]
                pre=np.r_[0.,phase[:-1]+rate[:-1]];at=(tt%20>=5)&(tt%20<15)&(pw==tt%20)
                diff=pw[at]-pre[at];assert np.all(diff>=0) and np.all((diff*2)%1==0)
                # Queue gripper proxy uses the command that would be executed on unit resume from
                # the attained phase. Pending hold keeps the previously applied sign explicitly.
                signwall=z['proposal'][pi[at],pw[at],6];signqueue=z['proposal'][pi[at],pre[at].astype(int),6]
                offsets.extend(diff.tolist());rows.append(dict(id=str(z['id']),ticks=int(at.sum()),lag=int((diff>0).sum()),
                      jaw_if_resumed_diff=int((signwall!=signqueue).sum()),max_lag=float(diff.max(initial=0)),lag_sum=float(diff.sum())))
        v=np.asarray(offsets);result[tag]=dict(rows=rows,eligible=len(v),behind=int((v>0).sum()),
            mean=float(v.mean()),median_if_delayed=float(np.median(v[v>0])) if (v>0).any()else None,
            jaw_if_resumed_diff=sum(r['jaw_if_resumed_diff']for r in rows),histogram={str(s):int((v==s).sum())for s in np.unique(v)})
    seal(ROOT/f'cursor_lag_seed{seed}.json',dict(seed=seed,result=result,scope='Actual physical wall age minus attained fractional plan phase immediately before an optional query (inclusive ages5..14). Mandatory deadlines excluded; consecutive observations from a run correlated. Jaw comparison is the next held-plan sign under unit resumption, prior to any new paid query.'))
    return result

if __name__=='__main__':
    import sys
    for seed in map(int,sys.argv[1:]):
        x=measure(seed);print({k:{a:v for a,v in r.items()if a!='rows'}for k,r in x.items()})
