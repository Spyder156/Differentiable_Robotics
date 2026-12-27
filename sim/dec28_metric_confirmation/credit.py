"""Audit where exact latent-partition training assigns supervision on complete demo windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from metric_model import MetricMotor,scales
from metric_train import SensorBank
from model import CONTEXT,TICKS


def summarize(partials):
    tasks=sorted(set(r['task'] for r in partials));per=[]
    for task in tasks:
        cases=[r for r in partials if r['task']==task];tot=lambda k:sum(r[k] for r in cases)
        n=tot('ticks');events=tot('event_ticks');windows=len(cases)
        # Null pairs windows from the same task with the same time-within-block,
        # exactly excluding the evaluated trajectory to avoid self-similarity.
        episode_ids={r['episode'] for r in cases};chance=None
        if len(episode_ids)>1:
            masses={ep:np.mean([r['mass'] for r in cases if r['episode']!=ep],axis=0) for ep in episode_ids}
            chance=sum(float(np.dot(r['mask'],masses[r['episode']])) for r in cases)/(3*windows)
        per.append(dict(task=task,episodes=len(episode_ids),windows=windows,ticks=n,event_ticks=events,expected_boundary_event_fraction=tot('event_mass')/(3*windows),
                   phase_matched_other_episode=chance,arm_mae_near=tot('arm_near')/events if events else None,
                   arm_mae_far=tot('arm_far')/(n-events) if n>events else None,gripper_accuracy_near=tot('grip_near')/events if events else None,
                   gripper_accuracy_far=tot('grip_far')/(n-events) if n>events else None))
    return dict(windows=len(partials),events=sum(r['transitions'] for r in partials),tasks=per)


@torch.no_grad()
def assess(net,bank,stats,text,route,seed,scope):
    ids=[];offsets=[]
    for i,n in enumerate(bank.size):
        off=np.arange(0,n-CONTEXT-TICKS+1,TICKS)
        ids.extend([i]*len(off));offsets.extend(off)
    rows=[];ids=np.asarray(ids);offsets=np.asarray(offsets)
    # Each of 489 rows has exactly three voluntary-or-forced interior starts.
    indicator=F.one_hot(net.starts[:,1:],TICKS).sum(1).float()
    for j in range(0,len(ids),36):
        idx=ids[j:j+36];off=offsets[j:j+36]
        x,q,p,t,truth=bank.read(idx,off,stats,text)
        motor,h,_=net.outputs(x,q,p,t,route)
        prior=net.log_prior(h);post=(prior-net.costs(motor,truth)/.025).softmax(1)
        mass=(post@indicator).cpu().numpy()
        if not np.allclose(mass.sum(1),3.,atol=1e-4):raise ValueError('Wrong posterior boundary mass')
        pos=torch.arange(TICKS,device=x.device);u=motor[:,pos//8*8,pos%8]*stats['as']+stats['am'];y=truth*stats['as']+stats['am']
        arm=(u[:,:,:6].clamp(-1,1)-y[:,:,:6]).abs().mean(-1).cpu().numpy()
        grip=((u[:,:,6]>0)==(y[:,:,6]>0)).float().cpu().numpy()
        command=y[:,:,6].cpu().numpy()>0
        before=(p[:,CONTEXT:,6]*stats['as'][6]+stats['am'][6]).cpu().numpy()>0
        changed=command!=before
        for i,episode in enumerate(idx):
            times=np.flatnonzero(changed[i]);ticks=np.arange(TICKS)
            almost=np.any(abs(ticks[:,None]-times[None])<=1,axis=1)
            rows.append(dict(episode=bank.rows[episode]['id'],task=int(bank.task[episode]),mask=almost,mass=mass[i],
                             ticks=TICKS,transitions=len(times),event_ticks=int(almost.sum()),event_mass=float(mass[i,almost].sum()),
                             arm_near=float(arm[i,almost].sum()),arm_far=float(arm[i,~almost].sum()),grip_near=float(grip[i,almost].sum()),grip_far=float(grip[i,~almost].sum())))
    return summarize(rows)


def run(root,base,text_path):
    split=json.loads((base/'design.json').read_text())['splits'];dest=root/'credit';dest.mkdir(exist_ok=True)
    with np.load(text_path) as f:
        words=torch.as_tensor(f['tokens'],device='cuda',dtype=torch.float32);mask=torch.as_tensor(f['mask'],device='cuda').bool()
        text=(words*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True)
    for scope in ['validation','unseen']:
        bank=SensorBank(base,split[scope],'inertia')
        for seed in (11,22,33):
            for kind in ('native','whitened'):
                path=root/'models'/f'inertia_{kind}_{seed}.pt'
                ck=torch.load(path,map_location='cuda',weights_only=True)
                m=MetricMotor(text.size(-1),scales(base/'projections.npz','inertia')).cuda().eval();m.load_state_dict(ck['weights'])
                for route in ('native','whitened'):
                    out=dest/f'{scope}_{kind}_{route}_{seed}.json'
                    if out.is_file():continue
                    r=assess(m,bank,ck['stats'],text,route,seed,scope);out.write_text(json.dumps(r,indent=1,allow_nan=False))
                    print(out.name,r['windows'],r['events'],flush=True)
    (root/'credit.complete').write_text('24 paired diagnostic panels')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('text',type=Path)
    a=p.parse_args();torch.set_num_threads(1);run(a.root,a.base,a.text)
