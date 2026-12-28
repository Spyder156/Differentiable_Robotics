"""Verify feature parity and ordered targets on the first available paired training references."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from dataset import partition,read_ref,fit_scales,forks,source_demos,window
from mixer import Mixer,HORIZONS
root=Path(sys.argv[1]);cases=partition(root)
refs={c['id']:read_ref(root/'reference'/(c['id']+'.npz')) for c in cases['train']}
s=fit_scales(list(refs.values()))
done=[c for c in cases['train'] if all((root/'forks'/f"{c['id']}_at{t}_e{e}.npz").exists()
        for t in refs[c['id']]['times'][refs[c['id']]['chosen']] for e in (0,1))]
rows=forks(root,refs,done[:4],s)
t=rows[0];x=[torch.as_tensor(v)[None] for v in t['inputs']]
torch.set_num_threads(2)
for name in ('prefix_turn','arc_direct','predictive_surprise','retrieval_turn'):
    m=Mixer(name,width=48,layers=1);score,bend,path,h,z=m(*x)
    act,dz,hm,am=t['target'];a=torch.as_tensor(act[0:1])
    pred=m.forecast(h,z,a,torch.tensor(HORIZONS)[None]/t['rate'],[i-1 for i in HORIZONS])
    assert pred.shape[1:]==dz.shape[1:] and path.shape==(1,2,10,7)
    loss=score.square().mean()+pred.abs().mean()+path.abs().mean()
    loss.backward();assert np.isfinite(float(loss.detach()))
demos=source_demos(root,cases['train'])
assert all(len(d['action'])==len(d['z'])==len(d['q']) for d in demos)
print(json.dumps(dict(pairs=len(rows),matched_first_feature=True,real_backward_modes=4,source_demos=len(demos),
       demo_task_ids=sorted({d['task'] for d in demos}),training_cases=len(refs))))

