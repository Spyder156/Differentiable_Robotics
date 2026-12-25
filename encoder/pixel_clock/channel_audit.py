"""After fitting, distinguish gripper history, exterior camera history and mixed-state dimensionality."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from deployment_audit import extract,margins
from evaluate import donor_order,metrics,paired
from pixel_clock_model import PixelClock,MODES
from train import read_data,sha,atomic


def rank(values):
    y=values.double().reshape(-1,values.shape[-1]);y=y-y.mean(0)
    eig=torch.linalg.eigvalsh(y.T@y).clamp_min(0).flip(0);p=eig/eig.sum().clamp_min(1e-15)
    return dict(dimensions=len(p),effective_rank_participation=float(1/p.square().sum().clamp_min(1e-15)),top1=float(p[0]),top3=float(p[:3].sum()))


def profile(x):
    return dict(pooled=rank(x),within_window=rank(x-x.mean(1,keepdim=True)),frame_differences=rank(x[:,1:]-x[:,:-1]))


@torch.inference_mode()
def run(root):
    freeze=json.loads((root/'models/lock.json').read_text());rows,raw,z,q,prev,_,cc=read_data(root);idx=[i for i,r in enumerate(rows) if r['split']=='test']
    selected=[rows[i] for i in idx];tasks=np.array([r['task'] for r in selected]);d=donor_order(selected);C=cc[idx].cpu().numpy();ref=C[:,2]
    rgb=raw[idx];z=z[idx];q=q[idx];prev=prev[idx];qf=q.clone();qf[...,6:8]=q[d,...,6:8]
    pf=prev.clone();pf[...,6]=prev[d,...,6]
    evidence={};full={};dims={'original_task_scene':profile(z)}
    for mode in MODES:
        bank={key:[] for key in ['real','camera','gripper','proprio_gripper','command_gripper','camera_gripper']}
        for seed in (11,22,33):
            rel=f'L8/{mode}_s{seed}.pt';path=root/'models'/rel
            if sha(path)!=freeze['models'][rel]:raise ValueError('Unexpected frozen pixel policy')
            ck=torch.load(path,map_location='cuda',weights_only=True);net=PixelClock(mode).cuda().eval();net.load_state_dict(ck['state'])
            vis=extract(net,rgb)
            if seed==11:
                ctx=((net.context(z,q,prev)-net.mu)/net.sd).clamp(-7,7);h=net.proj(net.rnn(net.mix(torch.cat([ctx,vis],-1)))[0])
                dims[mode]=dict(camera=profile(vis),mixed=profile(h))
            for key,image,pr,ac in [('real',vis,q,prev),('camera',vis[d],q,prev),('gripper',vis,qf,pf),
                ('proprio_gripper',vis,qf,prev),('command_gripper',vis,q,pf),('camera_gripper',vis[d],qf,pf)]:
                bank[key].append(margins(net,image,(z,pr,ac),ck['threshold']))
        prior=np.mean(bank['real'],0);rm,rt,rc=metrics(prior,C,ref,tasks);values={}
        for key,scores in bank.items():
            scores=np.mean(scores,0);m,ch,cost=metrics(scores,C,ref,tasks)
            values[key]=dict(cost=m['cost'],changed=int((ch!=rt).sum()),score_delta_mean_absolute=float(np.abs(prior-scores).mean()),real_minus_counterfactual=paired(rc,cost,tasks))
            full[mode+'_'+key]=scores
        evidence[mode]=values
    atomic(root/'results/channels.json',dict(n=len(idx),scope='Post-fit same-task channel reassignment on the same 200 held-out windows. All scene and instruction inputs are kept in their recipient unless named. The intervention changes the controller inputs while assessing the real recipient motor-cost table. It does not alter a simulated world.',
         donor=d.tolist(),gripper_channels='Observed left/right finger positions at q[6:8] and previous actually applied gripper action at prev[6]. EEF position, orientation and the preceding applied arm commands remain with the recipient.',
         frozen_study_sha256=sha(root/'models/lock.json'),channels=evidence,rank=dims))
    np.savez_compressed(root/'results/channel_scores.npz',**full)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');run(a.root)
