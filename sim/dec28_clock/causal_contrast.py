"""Test sensitivity to a moved object separately from sensitivity to a changed timing payoff."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from read_returns import fit


def analyze(root):
    with (root/'readers.json').open() as file:record=json.load(file)
    data=[]
    for p in sorted((root/'features').glob('*.npz')):
        with np.load(p) as f:r={k:f[k] for k in f.files}
        for k in ('part','key','task'):r[k]=str(r[k])
        r['robot_only']=np.zeros((len(r['q']),1),np.float32);data.append(r)
    assert len(data)==len(record['rows'])==112
    for a,b in zip(data,record['rows']):assert a['key']==b['key'] and int(a['shock'])==b['shock']
    scores={k:np.asarray(v).mean(0) for k,v in record['score'].items()}
    for k in ('direct','signed'):
        scores['robot_only_'+k]=np.mean([fit(data,'robot_only',k,seed) for seed in (11,22,33)],axis=0)
    for name in ('prediction','straight'):
        for measure in ('error','persist'):
            scores[measure+'_'+name]=np.array([np.sort(r.get(measure+'_'+name,np.zeros(17))[1:])[-4:].mean() for r in data])
    by_case={}
    for i,r in enumerate(data):
        if r['part']=='test':by_case.setdefault(r['key'],{})[int(r['shock'])]=i
    cells=[];q_diff=0.;action_diff=0.
    for key,indices in by_case.items():
        i,j=indices[0],indices[1];a,b=data[i],data[j];assert a['task']==b['task']
        q_diff=max(q_diff,float(np.abs(a['q']-b['q']).max()))
        action_diff=max(action_diff,float(np.abs(a['controls']-b['controls']).max()),float(np.abs(a['plan']-b['plan']).max()))
        gains=[int(x['success'][1])-int(x['success'][0]) for x in (a,b)]
        cells.append(dict(case=key,task=a['task'],near_approach=bool(a['near_approach']),decision_available=bool(a['eligible']),sham_gain=gains[0],moved_gain=gains[1],contrast=gains[1]-gains[0],
                          moved_observation={k:float(s[j]-s[i]) for k,s in scores.items()}))
    if q_diff>1e-6 or action_diff>1e-7:raise ValueError(('Nonvisual input changed across native matched variants',q_diff,action_diff))
    truth=np.asarray([r['contrast'] for r in cells]);informative=truth!=0;results={}
    for name in scores:
        values=np.asarray([r['moved_observation'][name] for r in cells]);d=values[informative]*truth[informative]
        meaningful=len(d)>0
        results[name]=dict(shock_raises=int((values>1e-8).sum()),shock_lowers=int((values< -1e-8).sum()),matched=len(values),
                           payoff_direction_correct=int((d>1e-8).sum()),payoff_direction_ties=int((abs(d)<=1e-8).sum()),informative=len(d),
                           spearman=(float(spearmanr(values,truth).statistic) if meaningful and len(np.unique(values))>1 and len(np.unique(truth))>1 else None))
    strata={}
    for near in (False,True):
        sel=np.array([r['near_approach']==near and r['decision_available'] for r in cells]);strata['approach' if near else 'fallback']=dict(starts=int(sel.sum()),changed_value=int((sel & informative).sum()))
    payload=dict(strata=strata,scope='Each native physical start has the same prior camera history, issued plan, and robot. The only manipulated variable is target XY. Compare the effect on the early-minus-late terminal return against the change in the reader score.',
                 n=len(cells),nonzero=int(informative.sum()),identical_robot_max=q_diff,identical_control_max=action_diff,cases=cells,models=results)
    tmp=root/'intervention_credit.part';tmp.write_text(json.dumps(payload,allow_nan=False,indent=2));tmp.replace(root/'intervention_credit.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(1);analyze(a.root)
