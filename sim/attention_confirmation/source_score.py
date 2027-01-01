"""Pair held imitation errors by instruction and average the three fit seeds first."""
import json
from pathlib import Path
import numpy as np

root=Path('/media/raghav/HardDrive1/ActionTokenisation/attention_confirmation')
modes=('dino_current','dino_history','inertia_current','inertia_history')
alphas=[0,.25,.5,1.]
metrics={}
data={}
for mode in modes:
    values=[];rows=[]
    for seed in (11,22,33):
        p=root/'cameras'/mode/'fit'/f'frozen_{seed}.json'
        info=json.loads(p.read_text());z=np.load(p.with_suffix('.npz'))
        errors=z['errors'];tasks=z['task']
        arm=alphas.index(info['alpha'])
        rows.append(dict(seed=seed,gain=info['alpha'],selected_update=info['selected_update'],
                         rank=info['turn_participation_rank'],future_leak=info['future_leak']))
        values.append(np.stack([errors[tasks==t,arm].mean(0) for t in np.unique(tasks)]))
        stock=np.stack([errors[tasks==t,0].mean(0) for t in np.unique(tasks)])
    data[mode]=np.mean(values,axis=0);data['stock']=stock
    metrics[mode]=dict(arm_mae=float(data[mode][:,0].mean()),fraction_wrong_gripper=float(data[mode][:,1].mean()),fits=rows)
pairs=[]
for a,b in [('dino_current','stock'),('inertia_history','stock'),('dino_history','dino_current'),
            ('inertia_history','inertia_current'),('inertia_history','dino_history'),('inertia_current','dino_current')]:
    d=data[a][:,0]-data[b][:,0]
    ix=np.random.default_rng(42).integers(0,len(d),(10000,len(d)))
    pairs.append(dict(a=a,b=b,mae_change=float(d.mean()),task95=np.quantile(d[ix].mean(1),[.025,.975]).tolist(),
                      relative_percent=float(100*d.mean()/data[b][:,0].mean()),favored_tasks=int((d<0).sum())))
out=dict(fit_windows=864,validation_windows=132,held_windows=660,held_tasks=len(tasks:=np.unique(tasks)),fit_seeds=3,
         stock=dict(arm_mae=float(stock[:,0].mean()),fraction_wrong_gripper=float(stock[:,1].mean())),
         held=metrics,paired=pairs)
p=root/'camera_source_scores.json';q=p.with_suffix('.part');q.write_text(json.dumps(out,indent=2)+'\n');q.replace(p)
