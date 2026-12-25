"""Compare the same starts under contact-informed and uniformly placed interventions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from branch_fit import data,models


def ci(values,tasks):
    ids=sorted(set(tasks))
    macro=np.array([np.mean([v for v,k in zip(values,tasks) if k==t]) for t in ids])
    sample=np.random.default_rng(12525).choice(macro,(12000,len(macro))).mean(1)
    return [float(np.mean(macro)),*np.quantile(sample,[.025,.975]).tolist()]


@torch.inference_mode()
def compare(contact,uniform):
    spec=json.loads((contact/'protocol.json').read_text())
    base=json.loads((uniform/'protocol.json').read_text())
    result={}
    for split in ('train','calibration','gate_heldout','motor_known_long'):
        rosters={k:data(r,p,split) for k,r,p in [('uniform',uniform,base),('event',contact,spec)]}
        first,second=rosters.values()
        if [v['key'] for v in first]!=[v['key'] for v in second]:raise ValueError('Paired rosters differ')
        keys=[r['key'] for r in first]
        records={}
        for design,root,rows in [('uniform',uniform,first),('event',contact,second)]:
            selector={}
            x=torch.as_tensor(np.stack([r['x'] for r in rows]),device='cuda')
            i=np.arange(len(rows));success=np.stack([r['success'] for r in rows]);steps=np.stack([r['steps'] for r in rows])
            u=np.stack([r['utility'] for r in rows])
            for learned,head in [('uniform',uniform),('event',contact)]:
                for mode,bank in models(head,'utility','cuda').items():
                    chosen=(torch.stack([m(x)-c for m,c in bank]).mean(0)<=0).int().cpu().numpy()
                    selector[learned+'_'+mode]=dict(success=int(success[i,chosen].sum()),steps=int(steps[i,chosen].sum()),utility=float(u[i,chosen].mean()))
            records[design]=dict(n=len(rows),reached=sum(r['reached'] for r in rows),
                early_only=int(sum(success[:,0]>success[:,1])),late_only=int(sum(success[:,0]<success[:,1])),
                early=int(success[:,0].sum()),late=int(success[:,1].sum()),oracle=int(success.max(1).sum()),
                steps_disagree=int(sum(steps[:,0]!=steps[:,1])),median_abs_step_change=float(np.median(abs(steps[:,0]-steps[:,1]))),
                selected=selector)
        trigger=[];event_disc=[];uniform_disc=[];step_signal=[]
        for a,b in zip(first,second):
            with np.load(contact/'pairs'/(b['key']+'.npz')) as v,np.load(uniform/'pairs'/(a['key']+'.npz')) as w:
                if str(v['reset'])!=str(w['reset']):raise ValueError('Uniform and targeted studies have different initial physics')
                trigger.append(str(v['trigger']))
                event_disc.append(int(v['success'][0]!=v['success'][1]))
                uniform_disc.append(int(w['success'][0]!=w['success'][1]))
                step_signal.append(abs(int(v['steps'][0])-int(v['steps'][1]))-abs(int(w['steps'][0])-int(w['steps'][1])))
        taskids=[(r['suite'],r['task']) for r in first]
        records['paired']=dict(triggered=trigger.count('predicted transition'),deadline=trigger.count('deadline'),finished=trigger.count('finished'),
            informative_effect=ci(np.array(event_disc)-uniform_disc,taskids),absolute_steps_effect=ci(step_signal,taskids))
        result[split]=records
    (contact/'sampling.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('contact',type=Path);p.add_argument('uniform',type=Path)
    a=p.parse_args();compare(a.contact,a.uniform)
