"""Intervene on post-opening observations while keeping the exact issued token fixed.

A 2×2×2×2 factorial replays held demonstration trajectories. The initial observation,
issued intention, goal, cadence and target tape are identical in all sixteen arms.
"""
import itertools
import json
from collections import defaultdict
import numpy as np
import torch
from train import R,write,sha
from model import IntentMotor

GROUPS=('images','arm_proprio','jaw_proprio','previous_command')
PRE=12
T=10

def freeze(value,live):
    if live:return value
    expand_shape=[-1,T]+[-1]*(value.ndim-2)
    return torch.cat([value[:,:PRE],value[:,PRE:PRE+1].expand(*expand_shape)],dim=1)

@torch.inference_mode()
def episode(motors,row,text):
    eid=row['id'];task=row['task'];device='cuda'
    with np.load(R/'original'/f'ep{eid}.npz') as d:
        rgb=torch.tensor(d['rgb'],device=device)
        q=torch.tensor(d['q'],device=device);a=torch.tensor(d['a'],device=device)
    prev=torch.cat([torch.zeros_like(a[:1]),a[:-1]])
    starts=torch.arange((len(a)//20)*2,device=device)*T
    if not len(starts):return []
    ts=(starts[:,None]+torch.arange(-PRE,T,device=device)).clamp_min(0)
    qs=q[ts];past=prev[ts];truth=a[ts[:,PRE:]]
    fs=[];ws=[]
    base=motors[0][1].parent
    for batch in rgb.split(96):
        f,w=base.frame_tokens(batch[:,0],batch[:,1]);fs.append(f);ws.append(w)
    front=torch.cat(fs)[ts];wrist=torch.cat(ws)[ts]
    lang=text[task][None].expand(len(starts),-1)
    conds=[(1,1,1,1)]+[bits for bits in itertools.product((0,1),repeat=4) if not all(bits)]
    rows=[];baseline={}
    command_switched=(truth[...,6]>0)!=(past[:,PRE:,6]>0)
    n_switch=int(command_switched.sum());count=truth.shape[0]*T
    for bits in conds:
        v,arm,jaw,act=bits
        st=torch.cat((freeze(qs[...,:6],arm),freeze(qs[...,6:],jaw)),-1)
        h=base.encode_tokens(freeze(front,v),freeze(wrist,v),st,freeze(past,act),lang)
        values=[]
        for name,m in motors:
            z=m.mix(h)[:,PRE:]
            if all(bits):baseline[name]=m.open(z[:,0])
            token,plan=baseline[name]
            age=torch.arange(T,device=device)[None].expand(len(starts),-1)
            y=m.execute(token[:,None],z,age,plan[:,None])
            native=m.native(y);armerr=(native[...,:6]-truth[...,:6]).abs().mean(-1)
            jawerr=((native[...,6]>0)!=(truth[...,6]>0)).float()
            rowout=dict(episode=eid,task=task,model=name,live=''.join(map(str,bits)),ticks=count,jaw_switch_ticks=n_switch,
                    arm_mae_sum=float(armerr.sum()),jaw_wrong=int(jawerr.sum()),switch_arm_mae_sum=float(armerr[command_switched].sum()),
                    switches_wrong=int(jawerr[command_switched].sum()),same_start_delta=float((m.issue_token(z[:,0])-token).abs().max()))
            assert rowout['same_start_delta']<2.e-5,rowout
            if all(bits):
                pi=m.native(plan[:,:T]);rowout.update(queued_arm_mae_sum=float((pi[...,:6]-truth[...,:6]).abs().mean(-1).sum()),
                        queued_jaw_wrong=int(((pi[...,6]>0)!=(truth[...,6]>0)).sum()))
            values.append(rowout)
        rows.extend(values)
    return rows

def interval(x):
    x=np.asarray(x);rng=np.random.default_rng(72);idx=rng.integers(0,len(x),(20000,len(x)))
    return dict(mean=float(x.mean()),instruction95=np.quantile(x[idx].mean(1),[.025,.975]).tolist(),lower=int((x<0).sum()),higher=int((x>0).sum()))

def score(rows):
    groups=defaultdict(lambda: np.zeros(5));data=defaultdict(dict)
    for r in rows:
        name=r['model'];k=r['live'];t=r['task']
        groups[name,k,t]+=np.array([r['ticks'],r['arm_mae_sum'],r['jaw_wrong'],r['jaw_switch_ticks'],r['switches_wrong']])
    for (name,k,t),stats in groups.items():
        n,arm,jaw,sw,swe=stats
        data[name,k][t]=[arm/n,jaw/n,swe/sw if sw else 0.]
    res={}
    for budget in (300,5400):
        names=[f'{seed}_{budget}' for seed in (11,22,33)]
        result={}
        for cond in (f'{i:04b}' for i in range(16)):
            tasks=sorted(data[names[0],cond]);x=np.mean([[data[name,cond][t] for t in tasks] for name in names],0)
            base=np.mean([[data[name,'1111'][t] for t in tasks] for name in names],0)
            result[cond]=dict(arm_mae=float(x[:,0].mean()),jaw_error=float(x[:,1].mean()),jaw_switch_error=float(x[:,2].mean()),
               arm_delta_from_full=interval(x[:,0]-base[:,0]),jaw_delta_from_full=interval(x[:,1]-base[:,1]))
        res[str(budget)]=result
    return res

def main():
    torch.set_num_threads(1)
    out=R/'sensor_factorial';out.mkdir(exist_ok=True)
    rfile=out/'registered.json'
    paths=[(f'{s}_{k}',R/'models'/f'intention_{s}_{k}.pt') for s in (11,22,33) for k in (300,5400)]
    registry=dict(source='all 131 held demonstration episodes; source-family task IDs10-39',groups=GROUPS,
                  intervention='hold each selected group to measured opening value at each subsequent tick; whole pre-opening history, task and issued token retained; fixed ten',
                  labels='target commands used only for evaluation. No refit. Switch = measured change in desired demo gripper sign at reported tick.',
                  checkpoints={name:sha(p) for name,p in paths})
    write(rfile,registry)
    models=[(n,IntentMotor.load(p)) for n,p in paths]
    with np.load(R/'inputs/text_clip.npz') as z:text=torch.tensor(((z['tokens']*z['mask'][...,None]).sum(1)/z['mask'].sum(1)[:,None]).astype('f'),device='cuda')
    rows=[]
    for i,r in enumerate(json.loads((R/'inputs/design.json').read_text())['splits']['validation']):
        rows.extend(episode(models,r,text))
        if i%30==0:print('evaluated held episodes',i,flush=True)
    write(out/'episodes.json',rows)
    bycode=score(rows);write(out/'scores.json',bycode);write(out/'complete.json',dict(episodes=131,conditions=16,models=6,source_sha=sha(rfile),scores=sha(out/'scores.json'),per_episode=sha(out/'episodes.json')))
if __name__=='__main__':main()
