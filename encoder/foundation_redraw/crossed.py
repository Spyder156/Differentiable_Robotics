"""Attribute variability of timing preferences to the first or replacement public plan."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from analyze import Clusters
from collect import actual_cost,digest


def register(root):
    if (root/'new_costs').exists() and list((root/'new_costs').glob('*.npz')):raise RuntimeError('Crossed attribution must be registered before new motor calls')
    dest=root/'code/crossed.py';data=Path(__file__).read_bytes()
    if dest.exists() and dest.read_bytes()!=data:raise ValueError('Presealed source differs')
    dest.write_bytes(data)
    result=dict(utc=datetime.now(timezone.utc).isoformat(),primary=digest(root/'registration.json'),analysis=digest(dest),
                design='Reuse the same three actual initial proposals and three noise-controlled families of second proposals per window in all nine combinations. Offline fixed-expert-observation scoring only; no new query, simulation or retraining.',
                estimators=['Variance of the centered five-cut cost preference due to initial vs second-plan random draw, using crossed additive factors, task bootstrap for the first fraction.',
                            'Gain over fixed8 from the initial realized optimum if only the initial plan changes, only the second plans change, or both independently change.',
                            'Agreement with realized optimum, and raw cost additivity residual across the 3x3 design.',
                            'The original best cut within each first draw with a fixed original replacement family, evaluated on independent replacement noise; and vice versa, distinguishing the maximum information available after observing the first realized plan. No policy sees a future plan.'],
                precision='Within a cost matrix that stitches genuine teacher-forced plans, absolute command differences decompose by temporal prefix and suffix. Winner selection is nonlinear. Randomization components describe only these three draws across the 200 registered observed windows.')
    path=root/'crossed_registration.json'
    if path.exists():
        prev=json.loads(path.read_text());result['utc']=prev['utc']
        if prev!=result:raise ValueError('Crossed preregistration differs')
    else:path.write_text(json.dumps(result,indent=2))
    print('crossed registration',digest(path),flush=True)


def score(root):
    main=json.loads((root/'registration.json').read_text());second=json.loads((root/'crossed_registration.json').read_text())
    if second['primary']!=digest(root/'registration.json') or second['analysis']!=digest(root/'code/crossed.py'):raise ValueError('Nested registered analysis changed')
    if not (root/'results.json').exists():raise ValueError('Complete primary redraw scoring first')
    cost=np.empty((len(main['windows']),3,3,5));std=np.maximum(main['source_action_std'],.001);ids=np.arange(len(cost))
    for w,r in enumerate(main['windows']):
        name=r['name'];bank=[]
        with np.load(root/'windows'/f'{name}.npz') as f:truth=f['action'].copy()
        for k in range(3):
            path=root/'original'/f'{name}.npz' if k==0 else root/'new_costs'/f'{name}_draw{k}.npz'
            with np.load(path) as f:bank.append(f['plans'].copy())
        for i,first in enumerate(bank):
            for j,second_plans in enumerate(bank):
                p=second_plans.copy();p[0]=first[0];cost[w,i,j]=actual_cost(p,truth,std)
    primary=np.load(root/'paired_costs.npz')['cost']
    if any(not np.allclose(cost[:,k,k],primary[k],rtol=0,atol=1e-10) for k in range(3)):raise ValueError('Diagonal differs from actual three primary draws')
    cluster=Clusters([r['task'] for r in main['windows']]);center=cost-cost.mean(3,keepdims=True)
    mean=center.mean((1,2),keepdims=True);first=center.mean(2,keepdims=True)-mean;replace=center.mean(1,keepdims=True)-mean
    residual=float(np.max(np.abs(center-(mean+first+replace))))
    v1=np.var(first[:,:,0,:],axis=1,ddof=1).mean(1);v2=np.var(replace[:,0],axis=1,ddof=1).mean(1)
    original=cost[:,0,0].argmin(1);raw_gain=cost[:,0,0,2]-cost[ids,0,0,original];effects={}
    for label,combos in [('only_initial',[(1,0),(2,0)]),('only_replacement',[(0,1),(0,2)]),('both',[(1,1),(2,2)])]:
        gains=np.stack([cost[:,i,j,2]-cost[ids,i,j,original] for i,j in combos]);correct=np.stack([cost[:,i,j].argmin(1)==original for i,j in combos])
        effects[label]=dict(independent_gain=cluster.mean(gains.mean(0)),fraction_of_original_gain=cluster.ratio(gains.mean(0),raw_gain),exact_win=cluster.mean(correct.mean(0)))
    conditional={}
    for name,keep in [('observed_initial','first'),('observed_replacement','second')]:
        gains=[]
        for known in range(3):
            other=[k for k in range(3) if k!=known]
            # Choose against one independent unknown draw, evaluate against the other, conditional on the same known plan.
            for a,b in [(other[0],other[1]),(other[1],other[0])]:
                train=cost[:,known,a] if keep=='first' else cost[:,a,known]
                test=cost[:,known,b] if keep=='first' else cost[:,b,known]
                choice=train.argmin(1);gains.append(test[:,2]-test[ids,choice])
        conditional[name]=cluster.mean(np.mean(gains,axis=0))
    result=dict(utc=datetime.now(timezone.utc).isoformat(),lock=digest(root/'crossed_registration.json'),windows=len(cost),tasks=len(cluster.ids),
                initial_noise_power=cluster.mean(v1),replacement_noise_power=cluster.mean(v2),initial_share_of_preference_noise=cluster.ratio(v1,v1+v2),
                max_centered_additivity_residual=residual,replacing_components=effects,conditional_winner_advantage=conditional)
    np.savez_compressed(root/'crossed_costs.npz',cost=cost)
    (root/'crossed_results.json').write_text(json.dumps(result,indent=2));print('initial fraction',result['initial_share_of_preference_noise'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('action',choices=['register','score']);a=p.parse_args()
    if a.action=='register':register(a.root)
    else:score(a.root)

