"""Matched per-frame policies and causal two-token timing study on LIBERO."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from one_cut import episode_splits
from tokenizer_train5 import ema

ROOT = Path('/workspace/aktok')
L = 32
CUTS = tuple(range(6,27))
SEEDS = (11,22,33)


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


def motion(state):
    delta = np.diff(state[:,:3],axis=0,prepend=state[:1,:3])
    return delta / np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-8)


def language():
    with np.load(ROOT/'text_clip.npz') as f:
        mask=f['mask'][...,None]
        return torch.tensor((f['tokens']*mask).sum(1)/mask.sum(1),device='cuda',dtype=torch.float32)


def data(source,ntrain=240):
    files=sorted((ROOT/'frozen_feats').glob('episode_*.npz'))
    splits=episode_splits(files,np.random.default_rng(824),ntrain,60)
    bank={}
    for split,paths in splits.items():
        bank[split]=[]
        for p in paths:
            with np.load(p) as f:
                a=f['actions'].astype('float32')
                if len(a)<L:
                    continue
                if source=='direction':
                    x=motion(f['state'])
                elif source=='inertia':
                    with np.load(ROOT/'encoder_v1c/features_all'/p.name) as z:
                        assert np.array_equal(z['actions'],a)
                        x=z['trained']
                else:
                    x=np.concatenate([f['cls'],f['grid'].reshape(len(a),-1)],axis=1)
                    if source=='smooth':
                        x=ema(x.astype('float32'),.25)
                bank[split].append(dict(x=x.astype('float16'),a=a,task=int(f['task_index']),ep=int(f['episode_index'])))
    train=bank['train']
    sample=np.concatenate([r['x'][::8] for r in train]).astype('float32')
    actions=np.concatenate([r['a'] for r in train])
    norm={k:torch.tensor(v,device='cuda') for k,v in dict(xm=sample.mean(0),xs=sample.std(0)+1e-3,
                am=actions.mean(0),ast=actions.std(0)+1e-3).items()}
    storage='cpu' if ntrain>240 else 'cuda'
    for rows in bank.values():
        for r in rows:
            r['x']=torch.from_numpy(r['x']).to(storage)
            r['a']=torch.from_numpy(r['a']).to(storage)
    return bank,norm


class FramePolicy(nn.Module):
    def __init__(self,dim,d=128):
        super().__init__()
        self.visual=nn.Linear(dim,d)
        self.text=nn.Linear(512,d)
        self.pos=nn.Parameter(torch.randn(L,d)*.02)
        block=nn.TransformerEncoderLayer(d,4,d*2,.05,batch_first=True,norm_first=True,activation='gelu')
        self.mixer=nn.TransformerEncoder(block,2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,7))
        self.token=nn.Linear(2*d+1,d)
        self.context=nn.MultiheadAttention(d,4,batch_first=True)
        self.plan=nn.Linear(d,d)
        self.feedback=nn.Linear(d,d)
        self.register_buffer('mask',torch.ones(L,L,dtype=torch.bool).triu(1),persistent=False)

    def encode(self,x,text):
        t=x.shape[1]
        inp=self.visual(x)+self.text(text)[:,None]+self.pos[:t]
        return self.norm(self.mixer(inp,mask=self.mask[:t,:t]))

    def chunks(self,h,cuts):
        # Completed first movement supplies the second plan with context. No future frames.
        b,t,d=h.shape
        idx=cuts.clamp(max=t-1)
        start=h[:,:1]
        curr=h[:,idx]
        mean=h.cumsum(1)[:,idx-1]/idx[None,:,None]
        disp=h[:,idx-1]-start
        duration=(idx/L)[None,:,None].expand(b,-1,-1)
        prior=self.token(torch.cat([mean,disp,duration],-1))
        kv=torch.stack([prior,curr],2).reshape(-1,2,d)
        mixed=self.context(curr.reshape(-1,1,d),kv,kv,need_weights=False)[0].reshape_as(curr)
        dest2=curr+self.plan(curr+mixed)
        dest1=start+self.plan(start)
        dest=torch.where(torch.arange(t,device=h.device)[None,None,:,None]<cuts[None,:,None,None],
                         dest1[:,:,None],dest2[:,:,None])
        return self.head(h[:,None]+self.feedback(dest-h[:,None]))

    def weights(self,h):
        cuts=torch.tensor(CUTS,device=h.device)
        left=h[:,cuts-3]-h[:,cuts-6]
        right=h[:,cuts]-h[:,cuts-3]
        turn=(right-left).norm(dim=-1)/(right.norm(dim=-1)+left.norm(dim=-1)+1e-6)
        hazard=torch.sigmoid((turn-.6)/.1)
        survival=F.pad((1-hazard[:,:-1]).cumprod(1),(1,0),value=1)
        return survival*torch.cat([hazard[:,:-1],torch.ones_like(hazard[:,-1:])],1)


def windows(rows,rng,b):
    ids=rng.integers(len(rows),size=b)
    return [(rows[i],int(rng.integers(len(rows[i]['a'])-L+1))) for i in ids]


def batch(entries,norm,words):
    x=torch.stack([r['x'][t:t+L] for r,t in entries]).to(norm['xm'].device,dtype=torch.float32)
    a=torch.stack([r['a'][t:t+L] for r,t in entries]).to(norm['am'].device)
    mask=torch.arange(L,device='cuda')[None,:]<torch.tensor([min(L,len(r['a'])-t) for r,t in entries],device='cuda')[:,None]
    return (x-norm['xm'])/norm['xs'],a,words[[r['task'] for r,_ in entries]],mask


def predict(model,h,mode,train,actions,norm,forced=None):
    if mode=='frame':
        y=model.head(h)
    elif mode=='fixed':
        y=model.chunks(h,torch.tensor([16],device=h.device))[:,0]
    else:
        prob=model.weights(h)
        if train and mode=='detach':
            prob=prob.detach()
        candidates=model.chunks(h,torch.tensor(CUTS,device=h.device))
        if train:
            truth=((actions-norm['am'])/norm['ast'])[:,None]
            return ((candidates-truth).abs().mean((2,3))*prob).sum(1).mean()
        cut=(prob.cumsum(-1)<.5).sum(-1) if forced is None else forced-6
        y=candidates[torch.arange(len(h),device=h.device),cut]
    if train:
        return (y-(actions-norm['am'])/norm['ast']).abs().mean()
    return y*norm['ast']+norm['am']


@torch.no_grad()
def evaluate(model,rows,norm,words,mode):
    model.eval()
    records=[]
    for r in rows:
        starts=list(range(0,len(r['a']),L))
        offsets=[min(t,len(r['a'])-L) for t in starts]
        x,a,text,_=batch([(r,t) for t in offsets],norm,words)
        # Pad the tail on the right, matching online history since the last block reset.
        last=len(r['a'])-starts[-1]
        if last<L:
            x[-1]=F.pad(x[-1,-last:],(0,0,0,L-last))
            a[-1]=F.pad(a[-1,-last:],(0,0,0,L-last))
        h=model.encode(x,text)
        pred=predict(model,h,mode,False,a,norm)
        error=(pred-a).abs().flatten(0,1)[:len(r['a'])]
        grip=((pred[...,6]>0)==(a[...,6]>0)).flatten()[:len(r['a'])]
        records.append(dict(ep=r['ep'],task=r['task'],frames=len(grip),mae=error.mean(0).tolist(),
                            normalized=float((error/norm['ast']).mean()),grip=float(grip.float().mean())))
    return records


def train(args):
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    bank,norm=data(args.source,args.ntrain);words=language()
    if args.source=='raw' and not (out.parent/'command_persistence.json').exists():
        persistence={}
        for split in ('validation','unseen'):
            errors=[];grips=[]
            for r in bank[split]:
                a=r['a'].to(norm['am'].device)
                previous=torch.cat([norm['am'][None],a[:-1]])
                errors.append((a-previous).abs()/norm['ast']);grips.append(a[:,6]>0)
            persistence[split]=dict(previous_command_teacher_forced=float(torch.cat(errors).mean()),
                                    closed_command_fraction=float(torch.cat(grips).float().mean()),frames=sum(map(len,grips)))
        write_json(out.parent/'command_persistence.json',persistence)
    for seed in args.seeds:
        for mode in args.modes:
            stem=f'{args.source}_{mode}_{seed}'
            if (out/(stem+'.json')).exists():
                continue
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            model=FramePolicy(len(norm['xm'])).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
            for step in range(args.steps):
                x,a,text,_=batch(windows(bank['train'],rng,16),norm,words)
                loss=predict(model,model.encode(x,text),mode,True,a,norm)
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
                if step%300==0:print(stem,step,float(loss),flush=True)
            result={s:evaluate(model,bank[s],norm,words,mode) for s in ('validation','unseen')}
            torch.save(dict(model=model.state_dict(),norm=norm,source=args.source,mode=mode,steps=args.steps,seed=seed,train_episodes=len(bank['train'])),
                       out/(stem+'.pt'))
            write_json(out/(stem+'.json'),result)
            print('done',stem,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=['raw','smooth','inertia','direction'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--modes',nargs='+',default=['frame'],choices=['frame','fixed','credit','detach'])
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--steps',type=int,default=900)
    p.add_argument('--ntrain',type=int,default=240)
    train(p.parse_args())
