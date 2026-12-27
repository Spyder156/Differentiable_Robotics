"""Audit precommitted scores when only the requested mug changes on identical physical history."""
import argparse
import json
from pathlib import Path
import numpy as np


def run(source,dest):
    rows=[];readers=None
    for path in sorted((source/'labels/test').glob('*.json')):
        data=json.loads(path.read_text());frozen=json.loads(path.with_name(path.stem+'_precommit.lock').read_text())
        assert data['digest']==frozen['digest']
        outcomes={row['chosen']:np.array(row['success'],dtype=int) for row in data['branches']}
        gain=np.array([outcomes[c][c]-outcomes[-1][c] for c in (0,1)])
        pred=frozen['predictions']
        names=sorted(n for n in pred if n.endswith('_ensemble'))
        if readers is None:readers=names
        if readers!=names:raise ValueError('Different reader coverage')
        score={k:np.asarray(pred[k]['score']).tolist() for k in names}
        rows.append(dict(key=path.stem,layout=data['group'],gain=gain.tolist(),difference=int(gain[1]-gain[0]),score=score))
    if len(rows)!=200:raise ValueError('Need both requests at every registered physical start')
    delta=np.array([r['difference'] for r in rows]);selected=delta!=0;groups=np.array([r['layout'] for r in rows]);models={}
    for name in readers:
        effect=np.array([np.diff(r['score'][name]).item() for r in rows])
        agreement=delta*effect
        counts=np.array([[np.sum((agreement>1e-8)&(groups==g)&selected),np.sum((abs(agreement)<=1e-8)&(groups==g)&selected),np.sum((groups==g)&selected)] for g in np.unique(groups)])
        rs=np.random.default_rng(12811).integers(len(counts),size=(12000,len(counts)));cs=counts[rs].sum(1);cs=cs[cs[:,2]>0]
        models[name]=dict(correct=int(counts[:,0].sum()),ties=int(counts[:,1].sum()),different=len(effect[selected]),
                          rank_accuracy=float((counts[:,0]+.5*counts[:,1]).sum()/counts[:,2].sum()),
                          cluster_interval=np.quantile((cs[:,0]+.5*cs[:,1])/cs[:,2],[.025,.975]).tolist(),
                          abs_effect_when_same=float(abs(effect[~selected]).mean()),abs_effect_when_different=float(abs(effect[selected]).mean()))
    d=dict(scope='Retrospective analysis of live scores committed before any of the two physical alternatives was executed. No refitting or test thresholds. Both goals at a physical start share all observations, prior controls and robot state. The two retry futures select different mugs for the same actuator.',
           total=len(rows),different=int(selected.sum()),prefer_red=int((delta>0).sum()),prefer_white=int((delta<0).sum()),equal=int((delta==0).sum()),
           models=models,rows=rows)
    dest.write_text(json.dumps(d,allow_nan=False,indent=2))
    print('paired histories',len(rows),'unequal payoff',int(selected.sum()))
    for name in ('raw_scalar_ensemble','raw_signed_ensemble','inertia_scalar_ensemble','v1c_scalar_ensemble','v1c_signed_ensemble','proprio_scalar_ensemble'):
        if name in models:print(name,models[name]['correct'],models[name]['ties'],models[name]['different'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('dest',type=Path);a=p.parse_args();run(a.source,a.dest)
