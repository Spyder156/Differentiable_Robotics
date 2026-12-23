"""Train a motion-independent duration control and intervene on shared timing weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from frame_policy import CUTS,L,FramePolicy,batch,data,language,windows,write_json


def cut_indices(model,h):
    return (model.weights(h).cumsum(-1)<.5).sum(-1)


def command(model,h,indices):
    c=torch.tensor(CUTS,device=h.device)
    return model.chunks(h,c)[torch.arange(len(h),device=h.device),indices]


def run(args):
    bank,norm=data('inertia');words=language()
    for seed in (11,22,33):
        done=args.out/f'inertia_intervene_{seed}.json'
        if done.exists():continue
        ck=torch.load(args.out/f'inertia_credit_{seed}.pt',weights_only=True)
        teacher=FramePolicy(len(norm['xm'])).cuda().eval()
        teacher.load_state_dict(ck['model'])
        torch.manual_seed(seed);m=FramePolicy(len(norm['xm'])).cuda()
        rng=np.random.default_rng(seed);perms=np.random.default_rng(seed+1)
        opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
        hist=[]
        for step in range(900):
            x,a,lang,_=batch(windows(bank['train'],rng,16),norm,words)
            with torch.no_grad():
                idx=cut_indices(teacher,teacher.encode(x,lang))
            hist.extend((idx+6).tolist())
            pred=command(m,m.encode(x,lang),idx[perms.permutation(len(idx))])
            loss=(pred-(a-norm['am'])/norm['ast']).abs().mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        m.eval();shuffle_records={};paired={}
        with torch.no_grad():
            for split in ('validation','unseen'):
                paired[split]=[];shuffle_records[split]=[]
                for r in bank[split]:
                    # Complete blocks only so every schedule gets exactly two calls.
                    entries=[(r,t) for t in range(0,len(r['a'])-L+1,L)]
                    x,a,lang,_=batch(entries,norm,words)
                    h=teacher.encode(x,lang);ci=cut_indices(teacher,h)
                    swapped=ci[perms.permutation(len(ci))]
                    row=dict(ep=r['ep'],task=r['task'],frames=len(ci)*L)
                    for name,indices in [('learned',ci),('midpoint',torch.full_like(ci,10)),('shuffled',swapped)]:
                        y=command(teacher,h,indices)*norm['ast']+norm['am']
                        row[name]=float(((y-a)/norm['ast']).abs().mean())
                    row['cuts']=(ci+6).tolist();paired[split].append(row)
                    y=command(m,m.encode(x,lang),swapped)*norm['ast']+norm['am']
                    err=(y-a).abs()
                    shuffle_records[split].append(dict(ep=r['ep'],task=r['task'],frames=len(ci)*L,
                        normalized=float((err/norm['ast']).mean()),mae=err.mean((0,1)).tolist(),
                        grip=float(((y[...,6]>0)==(a[...,6]>0)).float().mean())))
        torch.save({**ck,'model':m.state_dict(),'mode':'shuffle','train_cuts':hist},args.out/f'inertia_shuffle_{seed}.pt')
        write_json(args.out/f'inertia_shuffle_{seed}.json',shuffle_records)
        write_json(args.out/f'train_cuts_{seed}.json',hist)
        write_json(done,paired)
        print('done shuffled timing',seed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args())
