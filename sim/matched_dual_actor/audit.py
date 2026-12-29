"""Paired held-out demonstration schedules, camera interventions, and online state parity."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import ActorPolicy, DualActor, FIRST, LAST, HISTORY
from train import Demos, sha, write


@torch.inference_mode()
def check_stream(model, reference, bank, episode_start, steps=60):
    device='cuda'
    policy=ActorPolicy(model,device)
    idx=torch.arange(episode_start,episode_start+steps,device=device)
    first=bank.low[idx];previous=bank.rows['a'][(idx-1).maximum(first)].clone();previous[idx==first]=0
    obs=tuple(bank.rows[k][idx] for k in ('front','wrist','q'))
    language=bank.text[bank.tasks[idx[0]]]
    h=model.encode(*(x[None] for x in obs),previous[None],language[None])
    ordinary=model.native(model.forecasts(h[0]))
    max_state=0.;max_proposal=0.;max_score=0.;launches=[];mismatches=[]
    held=None;queried=0;used=False
    for t in range(steps):
        u,info=policy.step(*(x[t].cpu().numpy() for x in obs),previous[t].cpu().numpy(),language.cpu().numpy(),t)
        max_state=max(max_state,float(abs(h[0,t].cpu().numpy()-info['state']).max()))
        phase=t%20
        if phase==0:used=False
        request=phase==0
        if FIRST<=phase<=LAST and not used:
            anchor=torch.tensor([[t]],device=device)
            score=float(model.logit(h,anchor,torch.full_like(anchor,phase),held[None]))
            max_score=max(max_score,abs(score-info['utility']))
            request=phase==10 if model.mode=='fixed' else score>0 or phase==LAST
            if request:used=True
        if request:held=ordinary[t];queried=t;launches.append(t)
        if request!=info['start']:mismatches.append(t)
        max_proposal=max(max_proposal,float(abs(held[t-queried].cpu().numpy()-u).max()))
    assert max_state<.001 and max_proposal<.001 and max_score<.002 and not mismatches
    return dict(steps=steps,image_sources='two original archived views',max_mixed_state_abs=max_state,
                max_applied_action_abs=max_proposal,max_gate_logit_abs=max_score,launches=launches,
                query_mismatches=mismatches)


def features(model,cams,mask):
    front,wrist,q,prev,lang=cams
    if mask=='front_mean':front=model.front_mean.view(1,1,1,-1).expand_as(front)
    if mask=='wrist_mean':wrist=model.wrist_mean.view(1,1,1,-1).expand_as(wrist)
    if mask=='no_goal':lang=torch.zeros_like(lang)
    if mask=='no_proprio':q=model.q_mean.view(1,1,-1).expand_as(q)
    return model.encode(front,wrist,q,prev,lang)


def evaluate(root,modes=('fixed','direct','turn')):
    parent=root if (root/'data').is_dir() else root.parent
    bank=Demos(parent/'data')
    valid=bank.eligible['validation'];aligned=valid[(valid-bank.low[valid])%20==0]
    all_rows=[]
    parity={}
    for seed in (11,22,33):
        files={m:root/'models'/f'{m}_{seed}.pt' for m in modes}
        if not all(p.exists() for p in files.values()):continue
        models={m:ActorPolicy.load(files[m]).model for m in modes}
        for m,model in models.items():
            parity[f'{m}_{seed}']=check_stream(model,files[m],bank,int(aligned[0]))
        for indices in aligned.split(40):
            cams,target=bank.batch(indices)
            gold=target[:,0]
            ix=torch.arange(len(indices),device='cuda')
            sources=bank.offsets+HISTORY-1
            phases=bank.offsets[1:][None].expand(len(ix),-1)
            anchors=sources[None,1:].expand(len(ix),-1)
            for mask in ('observed','front_mean','wrist_mean','no_goal','no_proprio'):
                hs={m:features(models[m],cams,mask) for m in modes}
                for m,model in models.items():
                    y=model.native(model.forecasts(hs[m][:,sources]))
                    clock_names=modes if mask=='observed' else (m,)
                    for clock in clock_names:
                        if clock=='fixed':
                            split=torch.full_like(ix,10)
                        else:
                            logits=models[clock].logit(hs[clock],anchors,phases,y[:,0])[:,:-1]
                            split=torch.cat((logits>0,torch.ones_like(logits[:,:1],dtype=torch.bool)),1).int().argmax(1)+FIRST
                        t=bank.horizon[None].expand(len(ix),-1)
                        suffix=y[ix,split-FIRST+1]
                        action=torch.where((t<split[:,None])[...,None],y[:,0],suffix[ix[:,None],(t-split[:,None]).clamp_min(0)])
                        mae=(action[...,:6]-gold[...,:6]).abs().mean((1,2))
                        jaw=(action[...,6]==gold[...,6]).float().mean(1)
                        values=torch.stack((indices,bank.tasks[indices],split,mae,jaw),1).cpu().tolist()
                        all_rows.extend((seed,m,clock,mask,int(i),int(task),int(k),ma,ja) for i,task,k,ma,ja in values)
    assert all_rows
    metric_names=['native_arm_mae','gripper_accuracy','mean_second_tick']
    grouped=defaultdict(list)
    for seed,m,clock,mask,i,task,k,ma,ja in all_rows:
        grouped[m,clock,mask].append((seed,task,ma,ja,k))
    summary={}
    for key,group in grouped.items():
        v=np.array(group);by={int(task):v[v[:,1]==task,2:].mean(0) for task in np.unique(v[:,1])}
        summary['/'.join(key)]={'blocks_x_seeds':len(v),'pooled':dict(zip(metric_names,v[:,2:].mean(0))),
              'task_equal_weighted':dict(zip(metric_names,np.stack(list(by.values())).mean(0)))}
    intervals={}
    rng=np.random.default_rng(121109)
    for m in modes:
        for key in [(m,'fixed','observed'),*((m,m,k) for k in ('front_mean','wrist_mean','no_goal','no_proprio'))]:
            own=grouped[m,m,'observed'];other=grouped[key]
            a,b=np.array(own),np.array(other)
            assert np.array_equal(a[:,:2],b[:,:2])
            delta=a[:,2:4]-b[:,2:4]
            group=np.stack([delta[a[:,1]==t].mean(0) for t in np.unique(a[:,1])])
            bs=group[rng.integers(len(group),size=(4000,len(group)))].mean(1)
            intervals['/'.join(key)]={'comparison':'normal same-motor self-timing minus intervened alternative',
                'tasks':len(group),'point':group.mean(0).tolist(),'named_task_bootstrap_95':np.quantile(bs,[.025,.975],axis=0).tolist()}
    dest=root/'audit';dest.mkdir(exist_ok=True)
    split_summary=dict(source='131 validation demonstration episodes only; instruction-level bootstrap.',
       windows=len(aligned),tasks=len(torch.unique(bank.tasks[aligned])),seeds=sorted({r[0]for r in all_rows}),
       columns='seed,motor,clock,mask,source_frame,task,second_tick,native_arm_mae,gripper_accuracy'.split(','),
       metrics=summary,paired=intervals,parity=parity)
    np.savez_compressed(dest/'heldout_rows.npz',seed=np.array([r[0] for r in all_rows],dtype=np.int8),
       motor=np.array([r[1] for r in all_rows]),clock=np.array([r[2] for r in all_rows]),mask=np.array([r[3] for r in all_rows]),
       frame=np.array([r[4] for r in all_rows],dtype=np.int32),task=np.array([r[5] for r in all_rows],dtype=np.int8),
       second=np.array([r[6]for r in all_rows],dtype=np.int8),mae=np.array([r[7]for r in all_rows],dtype='f'),
       jaw=np.array([r[8]for r in all_rows],dtype='f'))
    split_summary['rows_sha256']=sha(dest/'heldout_rows.npz')
    write(dest/'summary.json',split_summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args()
    torch.set_float32_matmul_precision('highest');torch.set_num_threads(1)
    with torch.inference_mode():evaluate(args.root)
