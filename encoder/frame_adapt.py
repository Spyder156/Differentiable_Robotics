"""Matched action-supervised adaptation of the last attention query/value weights."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from frame_eval import backbone, normalize
from frame_policy import ROOT,L,FramePolicy,batch,data,evaluate,language,predict,windows,write_json


def run(args):
    ck=torch.load(args.weights,weights_only=True)
    source=ck['source'];seed=ck['seed'];mode=ck['mode'];norm=ck['norm'];words=language()
    bank,_=data(source)
    vision=backbone(source)
    for p in vision.parameters():p.requires_grad_(False)
    last=vision.backbone.encoder.layer[-1].attention
    selected=[last.q_proj.weight,last.v_proj.weight]
    for p in selected:p.requires_grad_(True)
    model=FramePolicy(len(norm['xm'])).cuda()
    model.load_state_dict(ck['model']);control=copy.deepcopy(model)
    lr=1e-4
    opt=torch.optim.AdamW([{'params':model.parameters(),'lr':lr},{'params':selected,'lr':2e-5}])
    opt_control=torch.optim.AdamW(control.parameters(),lr=lr)
    index={r['ep']:r['start'] for r in json.loads((ROOT/'frames224/index.json').read_text())}
    imgs=np.load(ROOT/'frames224/all_img.npy',mmap_mode='r')
    def raw(entries):
        return normalize(torch.from_numpy(np.concatenate([imgs[index[r['ep']]+t:index[r['ep']]+t+L] for r,t in entries])))
    torch.manual_seed(seed);rng=np.random.default_rng(seed+100)
    for step in range(args.steps):
        entries=windows(bank['train'],rng,2);x,a,text,_=batch(entries,norm,words)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            f=vision(raw(entries)).float().reshape(2,L,-1)
        features=(f-norm['xm'])/norm['xs']
        # Identical dropout realizations for the two continuations.
        torch.manual_seed(seed*10000+step)
        loss=predict(model,model.encode(features,text),mode,True,a,norm)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_([*selected,*model.parameters()],1);opt.step()
        torch.manual_seed(seed*10000+step)
        ctl=predict(control,control.encode(x,text),mode,True,a,norm)
        opt_control.zero_grad();ctl.backward();nn.utils.clip_grad_norm_(control.parameters(),1);opt_control.step()
        if step%50==0:print(source,seed,step,float(loss.detach()),flush=True)
    delta={name:p.detach().cpu() for name,p in vision.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for tag,m in [('continued',control),('adapted',model)]:
            stem=f'{source}_{tag}_{seed}' if mode=='frame' else f'{source}_{mode}_{tag}_{seed}'
            angular=[]
            if tag=='adapted':
                for split in ('validation','unseen'):
                    for r in bank[split]:
                        k=index[r['ep']];n=len(r['a'])
                        blocks=[]
                        for t in range(0,n,48):
                            x=normalize(torch.from_numpy(imgs[k+t:k+min(t+48,n)].copy()))
                            with torch.autocast('cuda',dtype=torch.bfloat16):
                                blocks.append(vision(x).half())
                        r['x']=torch.cat(blocks)
            for r in bank['unseen']:
                v=r['x'].float().diff(dim=0)
                valid=(v[1:].norm(dim=-1)>0)&(v[:-1].norm(dim=-1)>0)
                angle=torch.nn.functional.cosine_similarity(v[1:],v[:-1],dim=-1).clamp(-1,1).acos().rad2deg()
                angular.append(float(angle[valid].median()))
            result={s:evaluate(m,bank[s],norm,words,mode) for s in ('validation','unseen')}
            result['geometry']=dict(median_episode_turn=float(np.median(angular)),trainable_encoder=sum(p.numel() for p in selected) if tag=='adapted' else 0)
            out={**ck,'model':m.state_dict(),'adapt_steps':args.steps}
            if tag=='adapted':out['adapt']=delta
            torch.save(out,args.out/(stem+'.pt'));write_json(args.out/(stem+'.json'),result)
            print('done',stem,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=150)
    run(p.parse_args())
