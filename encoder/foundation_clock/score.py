"""Audit complete paired foundation-teacher waves and report differences at matched cost."""
import argparse
import json
from pathlib import Path

import numpy as np


def score(root):
    proto=json.loads((root/'protocol.json').read_text())
    modes=proto['modes'];out={};differences={}
    bank={}
    for c in proto['native_panel']:
        key=c['task'],c['init']
        for m in modes:
            p=root/'native'/f't{key[0]:02d}_i{key[1]:02d}_{m}.npz'
            if not p.exists():continue
            with np.load(p) as z:
                n=int(z['steps']);cuts=z['cuts'];plan=z['plans'];action=z['action']
                if not (len(action)==len(z['q'])==n and len(plan)==len(cuts) and cuts[0]==0 and cuts[-1]<n):raise ValueError('Invalid native log')
                for t in range(n):
                    j=np.searchsorted(cuts,t,'right')-1;age=t-cuts[j]
                    if age>=10 or not np.array_equal(plan[j,age],action[t]):raise ValueError('Command differs from original motor')
                for i in range(n//16):
                    b=cuts[(cuts>=16*i)&(cuts<16*(i+1))]
                    if len(b)!=2 or b[0]!=16*i or b[1]-b[0] not in range(6,11):raise ValueError('Different planner budget')
                if m=='fixed8' and not np.array_equal(cuts,np.arange(0,n,8)):raise ValueError('Wrong fixed control')
                bank.setdefault(key,{})[m]=dict(won=int(z['success']),n=n,starts=len(cuts),world=str(z['sim_digest']),image=str(z['camera_digest']))
    if len({c['suite'] for c in proto['native_panel']})!=1:raise ValueError('Expected one registered suite')
    tasks=sorted({c['task'] for c in proto['native_panel']})
    starts=[start for start in sorted({c['init'] for c in proto['native_panel']}) if all(set(bank.get((t,start),{}))==set(modes) for t in tasks)]
    keys=[(t,i) for t in tasks for i in starts]
    for k in keys:
        if len({(v['world'],v['image']) for v in bank[k].values()})!=1:raise ValueError('Paired worlds differ')
    if keys:
        for m in modes:
            r=[bank[k][m] for k in keys]
            out[m]=dict(success=sum(v['won'] for v in r),n=len(r),calls=sum(v['starts'] for v in r),steps=sum(v['n'] for v in r))
        for m in ('free','fixed8'):
            d=np.array([bank[k]['geometry']['won']-bank[k][m]['won'] for k in keys]).reshape(len(tasks),len(starts))
            boot=np.random.default_rng(251225).choice(d.mean(1),(6000,len(tasks))).mean(1)
            differences['geometry_minus_'+m]=dict(task_mean=float(d.mean()),wins=int((d>0).sum()),losses=int((d<0).sum()),
                task_95=np.quantile(boot,[.025,.975]).tolist())
            contrast=differences['geometry_minus_'+m]
            for field in ('n','starts'):
                delta=np.array([bank[k]['geometry'][field]-bank[k][m][field] for k in keys],dtype=float)
                per_task=delta.reshape(len(tasks),len(starts)).mean(1)
                samples=np.random.default_rng(251225).choice(per_task,(6000,len(tasks))).mean(1)
                unit='controls' if field=='n' else 'calls'
                contrast[unit+'_per_start']=dict(mean=float(per_task.mean()),task_95=np.quantile(samples,[.025,.975]).tolist())
            both=[k for k in keys if bank[k]['geometry']['won'] and bank[k][m]['won']]
            contrast['both_solved']=dict(n=len(both),controls_difference=(
                float(np.mean([bank[k]['geometry']['n']-bank[k][m]['n'] for k in both])) if both else None))

    result=dict(complete_starts=starts,traces=sum(len(v) for v in bank.values()),arms=out,paired=differences)
    p=root/'outcomes.json';tmp=p.with_suffix('.part');tmp.write_text(json.dumps(result,indent=2));tmp.replace(p)
    print(result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);a=cli.parse_args();score(a.root)
