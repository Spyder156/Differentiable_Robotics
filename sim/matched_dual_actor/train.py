"""Compare identical scratch motor architectures using differentiable in-demonstration restarts."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import DualActor, FIRST, LAST, HORIZON, HISTORY, ActorPolicy


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, data):
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(p)


class Demos:
    def __init__(self, directory):
        split = json.loads((directory / 'design.json').read_text())['splits']
        self.rows, self.eligible, self.counts = {}, {}, {}
        chunks = {key: [] for key in ('front','wrist','q','a')}
        low, high, tasks = [], [], []
        n = 0
        for part in ("train","validation"):
            allowed = []
            for row in split[part]:
                with np.load(directory / 'episodes' / row['file']) as f:
                    size = len(f['q'])
                    assert f['front'].shape == f['wrist'].shape == (size,17,32)
                    assert f['q'].shape == (size,8) and f['a'].shape == (size,7)
                    for k in chunks:
                        chunks[k].append(f[k])
                low.extend([n]*size)
                high.extend([n+size-1]*size)
                tasks.extend([row['task']]*size)
                allowed.extend(range(n,n+size-HORIZON+1))
                n += size
            self.eligible[part] = torch.tensor(allowed, device='cuda')
            self.counts[part] = dict(episodes=len(split[part]),eligible=len(allowed),
              tasks=sorted({r['task'] for r in split[part]}),ticks=n-self.counts.get('train',{}).get('ticks',0))
        for k,values in chunks.items():
            self.rows[k] = torch.as_tensor(np.concatenate(values), device='cuda')
        self.low, self.high, self.tasks = (torch.tensor(x,device='cuda') for x in (low,high,tasks))
        with np.load(directory / 'text_clip.npz') as f:
            masked = (f['tokens'] * f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
        self.text = torch.tensor(masked,dtype=torch.float32,device='cuda')
        train_n = self.counts['train']['ticks']
        self.stats = {}
        for k,x in self.rows.items():
            # Chunked moments preserve the original channel scale without holding the expanded bank.
            w = x[:train_n]
            sums = torch.zeros(x.shape[-1],device='cuda', dtype=torch.float64)
            sq = torch.zeros_like(sums)
            total = 0
            for chunk in w.split(1024):
                u = chunk.reshape(-1,x.shape[-1]).float()
                sums += u.sum(0)
                sq += u.square().sum(0)
                total += len(u)
            mean = sums/total
            sd = (sq/total - mean.square()).clamp_min(1.e-6).sqrt()
            self.stats[k] = (mean.float(),sd.float())
        self.rel = torch.arange(1-HISTORY,LAST+1,device='cuda')
        self.offsets = torch.tensor([0,*range(FIRST,LAST+1)],device='cuda')
        self.horizon = torch.arange(HORIZON, device='cuda')

    def batch(self, idx):
        t = torch.maximum(idx[:,None]+self.rel,self.low[idx][:,None])
        prior = torch.maximum(t-1,self.low[t])
        prev = self.rows['a'][prior].clone()
        prev[t==self.low[t]] = 0.
        camera = (self.rows['front'][t],self.rows['wrist'][t],self.rows['q'][t],prev,self.text[self.tasks[idx]])
        target_idx = (idx[:,None,None] + self.offsets[None,:,None] + self.horizon).minimum(self.high[idx][:,None,None])
        return camera,self.rows['a'][target_idx]

    def draw(self, part, batch, rng):
        ok = self.eligible[part]
        return ok[torch.randint(len(ok),(batch,),generator=rng,device='cuda')]


def losses(m, data, idx):
    cams,target = data.batch(idx)
    h = m.encode(*cams)
    sources = data.offsets + HISTORY - 1
    predictions = m.forecasts(h[:,sources])
    truth = m.norm('a', target)
    arm = F.smooth_l1_loss(predictions[...,:6].float(),truth[...,:6],reduction='none',beta=.2).mean(-1)
    jaw = F.binary_cross_entropy_with_logits(predictions[...,6].float(),(target[...,6]>0).float(),reduction='none')
    err = arm+.35*jaw
    pos = data.horizon
    split = data.offsets[1:]
    mask0 = pos[None,:]<split[:,None]
    mask1 = pos[None,:]<(HORIZON-split[:,None])
    costs = ((err[:,:1]*mask0).sum(-1) + (err[:,1:]*mask1).sum(-1))/HORIZON
    native0 = m.native(predictions[:,0]).detach()
    origins = sources[None,1:].expand(len(idx),-1)
    stages = split[None].expand(len(idx),-1)
    logits = m.logit(h,origins,stages,native0)[:,:-1]
    hazard = logits.sigmoid().clamp(1e-5,1-1e-5)
    future = costs[:,-1].detach()
    advantages = []
    for j in range(LAST-FIRST-1,-1,-1):
        advantages.append(future-costs[:,j].detach())
        future = hazard[:,j].detach()*costs[:,j].detach()+(1-hazard[:,j].detach())*future
    advantages = torch.stack(advantages[::-1],1)
    survivors = torch.cat((torch.ones_like(hazard[:,:1]),(1-hazard).cumprod(1)),1)
    weights = torch.cat((hazard,torch.ones_like(hazard[:,:1])),1)*survivors
    hard = torch.cat((logits>0,torch.ones_like(hazard[:,:1],dtype=torch.bool)),1).int().argmax(1)
    if m.mode=='fixed':
        hard = torch.full_like(hard,10-FIRST)
        loss = costs[:,10-FIRST].mean()+.5*err.mean()
    else:
        # Regression to the relative rollout cost of refreshing now versus following this same
        # stochastic gate in the later expert states. The motor still gets ordinary action gradients.
        credit = F.binary_cross_entropy_with_logits(logits,(advantages/.025).sigmoid())
        loss = (weights*costs).sum(1).mean()+.5*err.mean()+.22*credit
    ix = torch.arange(len(idx),device=idx.device)
    selected = hard+FIRST
    output = torch.where((pos[None,:]<selected[:,None])[:,:,None],m.native(predictions[:,0]),
        m.native(predictions[ix,hard+1])[ix[:,None],(pos[None,:]-selected[:,None]).clamp_min(0)])
    gold = target[:,0]
    metrics = torch.stack((costs[ix,hard].mean(),costs[:,10-FIRST].mean(),costs.min(1).values.mean(),
        (output[...,:6]-gold[...,:6]).abs().mean(), (output[...,6]==gold[...,6]).float().mean(),
        selected.float().mean(),(selected==10).float().mean(),advantages.abs().mean()))
    return loss,metrics,selected


@torch.inference_mode()
def evaluate(m,bank,idx):
    m.eval()
    val, count = [],torch.zeros(11,dtype=torch.int64,device='cuda')
    for batch in idx.split(64):
        _,metrics,selected = losses(m,bank,batch)
        val.append(metrics)
        count.add_(torch.bincount(selected-FIRST,minlength=11))
    names = ['selected_demo_cost','fixed_same_weights_cost','clairvoyant_demo_cost','native_arm_mae',
             'gripper_accuracy','mean_split','fraction_at_ten','absolute_cost_contrast']
    return dict(zip(names,torch.stack(val).mean(0).cpu().tolist())),count.cpu().tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    p.add_argument('--steps',type=int,default=1800);p.add_argument('--batch',type=int,default=40)
    p.add_argument('--modes',nargs='+',default=['fixed','direct','turn'])
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    root=args.root;out=root/'models';out.mkdir(parents=True,exist_ok=True)
    bank=Demos(root/'data')
    val=bank.draw('validation',1024,torch.Generator(device='cuda').manual_seed(19702))
    for seed in args.seeds:
        for mode in args.modes:
            target=out/f'{mode}_{seed}.pt'
            if target.with_suffix('.json').exists():
                assert json.loads(target.with_suffix('.json').read_text())['sha256']==sha(target)
                continue
            torch.manual_seed(seed)
            model=DualActor(mode).cuda()
            for k,(mu,sd) in bank.stats.items():
                getattr(model,k+'_mean').copy_(mu);getattr(model,k+'_sd').copy_(sd)
            init=hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes() for x in model.parameters())).hexdigest()
            rng=torch.Generator(device='cuda').manual_seed(seed+42429)
            opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.0003)
            start=time.monotonic();schedule=hashlib.sha256();check={}
            for step in range(1,args.steps+1):
                if step==int(args.steps*.75):
                    for group in opt.param_groups:group['lr']=.0003
                idx=bank.draw('train',args.batch,rng)
                schedule.update(idx.cpu().numpy().tobytes())
                model.train();loss,metrics,_=losses(model,bank,idx)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.0);opt.step()
                if step%100==0 or step==1:
                    print(mode,seed,step,round(float(loss),5),round(time.monotonic()-start,2),flush=True)
                if step in (args.steps//2,args.steps):
                    check[str(step)] = evaluate(model,bank,val)
            tmp=target.with_suffix('.part')
            torch.save(dict(mode=mode,state=model.state_dict()),tmp);tmp.replace(target)
            receipt=dict(mode=mode,seed=seed,updates=args.steps,batch=args.batch,seconds=time.monotonic()-start,
                sha256=sha(target),schedule=schedule.hexdigest(),initial=init,source=bank.counts,
                validation=check,parameters=sum(p.numel() for p in model.parameters()),
                model=sha(Path(__file__).with_name('model.py')),training=sha(Path(__file__)))
            write(target.with_suffix('.json'),receipt)
            print('FROZEN',mode,seed,receipt['sha256'],flush=True)
    write(root/'fit.complete',{'models':[p.name for p in out.glob('*.json')]})


if __name__=='__main__':
    main()
