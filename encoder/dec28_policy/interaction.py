from audit import PARTS,key,interval
from itertools import product
import numpy as np


def integrate(summary,modes,expected):
    effects=[]
    for rep,clock in product(('predictive','straight'),('signed','direct')):
        surface={a:{key(r):r for r in modes['test',a]} for a in (rep+'_'+clock,rep+'_fixed','dino_'+clock,'dino_fixed')}
        for group,suites in PARTS.items():
            goals=sorted(k for k in expected['test'] if k[0] in suites)
            seen=[k for k in goals if all(k in arm for arm in surface.values())]
            effect=dict(rep=rep,clock=clock,group=group,observed=len(seen),required=len(goals),complete=len(seen)==len(goals))
            if effect['complete']:
                exact=all(len({tuple(arm[k]['start']) for arm in surface.values()})==1 for k in seen)
                effect['exact_starts']=exact
                if exact:
                    d=[surface[rep+'_'+clock][k]['success']-surface[rep+'_fixed'][k]['success']-surface['dino_'+clock][k]['success']+surface['dino_fixed'][k]['success'] for k in seen]
                    effect.update(difference_of_differences=float(np.mean(d)),task_bootstrap_95=interval(d,[k[:2] for k in seen]))
            effects.append(effect)
    summary['interaction']=effects
