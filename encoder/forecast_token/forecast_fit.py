"""Train an anticipation head with exact enumeration of three equal-cost segmentations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from anchor import BASE,D,components
from model import Forecast,HORIZONS
# Load the vectorized, frozen, variable-history planner shared by the primary study.
from train import prior


def records(directory,entries):
    data=[]
    for entry in entries:
        with np.load(directory/'episodes'/entry['file']) as f:
            if len(f['a'])<42:continue
            data.append(dict(id=entry['id'],task=entry['task'],**{k:torch.as_tensor(f[k].copy()) for k in ('z','q','a','anchor')}))
    return data


def batch(examples,offsets):
    # Histories have variable lengths and are processed from the beginning of each demonstration.
    zs=pad_sequence([e['z'][:s+36] for e,s in zip(examples,offsets)],batch_first=True).cuda().float()
    qs=pad_sequence([e['q'][:s+36] for e,s in zip(examples,offsets)],batch_first=True).cuda().float()
    acts=pad_sequence([e['a'][:s+36] for e,s in zip(examples,offsets)],batch_first=True).cuda().float()
    return zs,qs,acts


def window(net,pol,decoder,norm,examples,offsets,mode):
    z,q,a=batch(examples,offsets)
    prev=F.pad(a[:,:-1],(0,0,1,0))
    h,_=net.encode(z,q,prev)
    b=len(examples);br=torch.arange(b,device=z.device);t=torch.tensor(offsets,device=z.device)
    origin=z[br,t];context=h[br,t];scene=z[:,0]
    ks=t//10
    history=z.new_zeros(b,int(ks.max())+1,2*D)
    for i,(e,s) in enumerate(zip(examples,offsets)):
        k=s//10
        if k:
            history[i,:k]=torch.cat([e['z'][:s:10],e['anchor'][:k]],1).to(z.device).float()
    first=prior(pol,scene,history[:,:int(ks.max())],ks)
    path,ctx=net.forecast(context,first)
    logits=net.scores(path,ctx,mode)
    candidates=[];regularizer=0
    for l in HORIZONS:
        move=path[:,l];t2=t+l
        paired=history.clone();paired[br,ks]=torch.cat([origin,move.detach()],1)
        base2=prior(pol,scene,paired,ks+1)
        path2,_=net.forecast(h[br,t2],base2)
        error=0.
        for st,n,disp in ((t,l,move),(t2,20-l,path2[:,20-l])):
            times=st[:,None]+torch.arange(n,device=z.device)
            observed=z[br[:,None],times];begin=observed[:,0]
            pred=decoder(observed,begin+disp,begin,torch.zeros(b,n,dtype=torch.bool,device=z.device))
            expert=(a[br[:,None],times]-norm['a_mean'])/norm['a_std']
            error=error+(pred-expert).abs().mean(-1).sum(1)/20
        candidates.append(error)
        regularizer=regularizer+F.smooth_l1_loss(path2[:,20-l],z[br,t+19]-z[br,t2])/3
    errs=torch.stack(candidates,1)
    prob=logits.softmax(1);selected=prob.argmax(1)
    if mode=='fixed':
        loss=errs[:,1].mean();selected=torch.ones_like(selected)
    else:
        target=(-(errs.detach()-errs.detach().mean(1,keepdim=True))/.035).softmax(1)
        loss=(prob*errs).sum(1).mean()+.16*F.kl_div(logits.log_softmax(1),target,reduction='batchmean')
    times=t[:,None]+torch.arange(21,device=z.device)
    # Geometry and endpoint remain anchored to actual observed future state during training.
    loss=loss+.2*errs.mean()+.12*F.smooth_l1_loss(path,z[br[:,None],times]-origin[:,None])+.07*regularizer
    return loss,errs.detach()[br,selected].cpu().numpy(),selected.detach().cpu().numpy(),errs.detach().cpu().numpy()


def schedule_inputs(dataset,n,seed):
    rng=np.random.default_rng(seed)
    for _ in range(n):
        inds=rng.integers(len(dataset),size=12)
        examples=[dataset[i] for i in inds]
        offsets=[20*int(rng.integers(1+(len(e['a'])-40)//20)) for e in examples]
        yield examples,offsets


def run(root,dir,steps):
    dir.mkdir(parents=True,exist_ok=True)
    cache=root/'cache';manifest=json.loads((cache/'manifest.json').read_text())
    entries=manifest['splits']
    pools={'train':records(cache,entries['train'])}
    if not pools['train']:
        raise ValueError('Unexpected split labels in the source manifest')
    norm={k:torch.as_tensor(v,device='cuda').float() for k,v in dict(np.load(BASE/'norm.npz')).items()}
    pol,dec=components('cuda')
    for seed in (11,22,33):
        for mode in ('geometry','free','fixed'):
            f=dir/f'{mode}_{seed}.pt'
            if f.exists():continue
            torch.manual_seed(seed);net=Forecast().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.003)
            for i,(examples,offsets) in enumerate(schedule_inputs(pools['train'],steps,seed),1):
                loss,_,_,_=window(net,pol,dec,norm,examples,offsets,mode)
                if not torch.isfinite(loss):raise ValueError('Nonfinite training')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
                if i%100==0:print(seed,mode,i,float(loss),flush=True)
            tmp=f.with_suffix('.partial')
            torch.save(dict(model=net.cpu().state_dict(),mode=mode,seed=seed,steps=steps),tmp);tmp.replace(f)
            print('sealed',f.name,flush=True)
    pools.update(validation=records(cache,entries['validation']),test=records(cache,entries['unseen']))
    for f in sorted(dir.glob('*.pt')):
        ck=torch.load(f,weights_only=True);net=Forecast().cuda().eval();net.load_state_dict(ck['model'])
        result={}
        with torch.no_grad():
            for split in ('validation','test'):
                errors=[];choices=[];arms=[]
                for examples,offsets in schedule_inputs(pools[split],20,913):
                    _,e,c,all_errors=window(net,pol,dec,norm,examples,offsets,ck['mode'])
                    errors.extend(e.tolist());choices.extend(c.tolist());arms.extend(all_errors.tolist())
                result[split]=dict(n=len(errors),normalized_action_l1=float(np.mean(errors)),fixed10_l1=float(np.mean(np.array(arms)[:,1])),
                                   hindsight_l1=float(np.array(arms).min(1).mean()),counts=np.bincount(choices,minlength=3).tolist())
        (dir/(f.stem+'.json')).write_text(json.dumps(dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),metrics=result),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('dir',type=Path);p.add_argument('--steps',type=int,default=450)
    args=p.parse_args();run(args.root,args.dir,args.steps)
