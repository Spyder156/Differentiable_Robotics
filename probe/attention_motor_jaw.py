"""Identify when a bounded action write can change the released motor's gripper decision."""
import json
from pathlib import Path
import numpy as np
import torch
from attention_motor import Refiner
root=Path('/workspace/attention_motor');fit=root/'goal_fit'
assert (fit/'weights_lock.json').exists()
allowed=set(json.loads((fit/'source.json').read_text())['train_tasks'])
samples=[]
for p in sorted((root/'data').glob('*.npz')):
    part,tid,eid=p.stem.split('_');tid=int(tid)
    if tid not in allowed:
        with np.load(p) as z:samples.append((tid,*[z[k] for k in ('rgb','robot','plan','actions')]))
torch.set_num_threads(1);report={}
for seed in (11,22,33):
    for name,n in [('one',1),('two',1),('two',2),('shared',1),('shared',2)]:
        m=Refiner.load(fit/f'{name}_{seed}.pt');cnt=dict(controls=0,stock_missed=0,potential_corrections=0,corrected=0,broken=0,sign_changed=0)
        scale=m.scales[n]
        for task in sorted(set(s[0] for s in samples)):
            x,q,a,y=[np.concatenate([s[j] for s in samples if s[0]==task]) for j in range(1,5)]
            m.set_goal(task)
            for j in range(0,len(x),16):
                old=a[j:j+16];truth=y[j:j+16,:,6]>0
                pred=m.refine(x[j:j+16],q[j:j+16],old,passes=n)[...,6]>0
                wrong=(old[...,6]>0)!=truth
                reachable=np.abs(old[...,6])<.2*n*scale
                cnt['controls']+=truth.size;cnt['stock_missed']+=int(wrong.sum())
                cnt['potential_corrections']+=int((wrong & reachable).sum())
                cnt['corrected']+=int((wrong & (pred==truth)).sum())
                cnt['broken']+=int((~wrong & (pred!=truth)).sum())
                cnt['sign_changed']+=int(((old[...,6]>0)!=pred).sum())
        report[f'{name}_{seed}/pass{n}']=dict(alpha=scale,max_abs_write=.2*n*scale,**cnt)
out=fit/'jaw_reachability.json';out.write_text(json.dumps(dict(scope='660 held demonstration windows, continuous native command threshold 0; no simulator outcome used.',rows=report),indent=2)+'\n')
print(report['two_11/pass2'])
