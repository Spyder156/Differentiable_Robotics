"""Joint sensory encoding, causal stopping and action generation, with matched cut-gradient control."""
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from policy import Actor,H,K
from clock import Clock,probabilities,decisions
from straight_model import VisualEncoder,guards,curvature
from train_actor import ROOT,Bank,language,digest,atomic

OPTIONS=(0,6,7,8,9,10,11,12,13,14)
VARIANTS=('joint','stopped','direct')


class System(nn.Module):
    def __init__(self,variant):
        super().__init__();self.variant=variant
        self.image=VisualEncoder(False);self.actor=Actor();self.clock=Clock('direct' if variant=='direct' else 'signed')

    def source(self,root,seed):
        loc=root/'encoders/straight.pt';self.image.load_state_dict(torch.load(loc,weights_only=True)['encoder'])
        actor=root/'models'/f'straight_{seed}.pt';r=json.loads(actor.with_suffix('.json').read_text())
        if r['weight']!=digest(actor):raise ValueError('Actor source changed')
        self.actor.load_state_dict(torch.load(actor,weights_only=True))
        clock=root/'routers'/f"straight_{seed}_{'direct' if self.variant=='direct' else 'signed'}.pt"
        ck=torch.load(clock,weights_only=True);cr=json.loads(clock.with_suffix('.json').read_text())
        if cr['weights']!=digest(clock) or cr['actor_sha256']!=r['weight']:raise ValueError('Clock ancestry mismatch')
        self.clock.load_state_dict(ck['weights'])
        return float(ck['threshold']),dict(visual=digest(loc),actor=r['weight'],clock=digest(clock))

    def forward(self,raw,q,previous,task,truth,stop=None):
        z=self.image(raw).half().float();a=self.actor
        with torch.autocast('cuda',dtype=torch.bfloat16):
            mixed=a.observe(z,q,previous,task);histories=torch.stack([mixed[:,t:t+H] for t in OPTIONS],1)
            y,_,_=a.plan(histories.reshape(-1,H,histories.shape[-1]))
        y=y.float().reshape(len(raw),len(OPTIONS),K,7)
        target=(truth-a.am)/a.astd
        base=(y[:,0]-target).abs().mean(-1);cost=[]
        for j,t in enumerate(OPTIONS[1:],1):
            changed=(y[:,j,:K-t]-target[:,t:]).abs().mean(-1)
            cost.append((base[:,:t].sum(1)+changed.sum(1))/K)
        mixed=mixed[:,H-1:].float()
        detach=self.variant=='stopped' if stop is None else stop
        scores=self.clock(mixed.detach() if detach else mixed)
        return torch.stack(cost,1),scores,z


class Blocks:
    def __init__(self,base):
        self.b=base;self.keys=torch.cat([torch.arange(i,i+n-K+1,device='cuda') for i,n in base.ranges if n>=K])
    def get(self,indices,lang):
        starts=self.keys[indices];d=self.b.d
        hist=torch.maximum(starts[:,None]+torch.arange(1-H,K,device='cuda'),d['begin'][starts,None])
        prev=d['a'][(hist-1).clamp_min(0)]*(hist>d['begin'][hist])[:,:,None]
        return d['v'][hist].float(),d['q'][hist],prev,lang[d['task'][starts]],d['a'][hist[:,H-1:]]


def loss(raw,cost,scores,z,reference,threshold):
    p=probabilities(scores-threshold)
    controlled=cost.detach()
    sigma=controlled.std(1,keepdim=True).clamp_min(.012)
    regret=(controlled-controlled.mean(1,keepdim=True))/sigma
    routing=(p*regret).sum(1).mean()
    motor=(p.detach()*cost).sum(1).mean()
    with torch.no_grad():prior=reference(raw)
    preservation=F.smooth_l1_loss(z,prior)+.2*guards(z,raw)+.05*curvature(z[:,:,0,:])
    return motor+.085*routing+.12*preservation,routing


def gradient_test(net,batch,reference,threshold):
    # cuDNN needs the training forward tape for GRU derivatives. The clock and motor use zero dropout.
    net.train()
    def one(stop):
        cost,scores,z=net(*batch,stop=stop);_,routing=loss(batch[0],cost,scores,z,reference,threshold)
        groups=(list(net.image.parameters()),list(net.actor.sensor.parameters()),list(net.clock.parameters()))
        ps=sum((list(g) for g in groups),[]);grads=torch.autograd.grad(routing,ps,allow_unused=True)
        report={};start=0
        for name,gr in zip(('vision','mixer','clock'),groups):
            vals=[g.detach().float().square().sum() for g in grads[start:start+len(gr)] if g is not None]
            report[name]=float(torch.stack(vals).sum().sqrt()) if vals else 0.;start+=len(gr)
        return cost.detach(),scores.detach(),report
    c,s,g=one(False);d,t,h=one(True)
    values=dict(through=g,stop=h,max_cost_delta=float((c-d).abs().max()),max_logit_delta=float((s-t).abs().max()))
    if values['max_cost_delta'] or values['max_logit_delta'] or g['vision']<=0 or g['mixer']<=0 or h['vision'] or h['mixer'] or h['clock']<=0:
        raise ValueError(f'Broken clock-gradient control {values}')
    return values


@torch.inference_mode()
def measure(net,bank,lang,threshold,tune):
    net.eval();costs=[];outs=[];raws=[];selected=torch.arange(0,len(bank.keys),29 if tune else 37,device='cuda')
    for ix in selected.split(40):
        b=bank.get(ix,lang);c,s,z=net(*b);costs.append(c);outs.append(s);raws.append(z[:,H-1,0].float())
    cost=torch.cat(costs);scores=torch.cat(outs);v=torch.cat(raws);ids=torch.arange(len(cost),device='cuda')
    score=lambda t:float(cost[ids,decisions(scores,t)].mean())
    if tune:value,threshold=min((score(t),float(t)) for t in np.arange(-5,5.01,.25))
    else:value=score(threshold)
    eig=torch.linalg.eigvalsh(torch.cov(v.T)).clamp_min(0);p=eig/eig.sum().clamp_min(1e-10)
    return dict(count=len(ids),threshold=float(threshold),chosen=value,fixed=float(cost[:,4].mean()),
                oracle=float(cost.min(1).values.mean()),global_effective_rank=float((-(p*p.clamp_min(1e-10).log()).sum()).exp()))


def train(root,variant,seed,spec,lang):
    out=root/'joint';out.mkdir(exist_ok=True);path=out/f'{variant}_{seed}.pt';js=path.with_suffix('.json')
    if js.exists():return
    torch.manual_seed(seed);net=System(variant).cuda();threshold,hashes=net.source(root,seed)
    teacher=VisualEncoder(False).cuda().eval();teacher.load_state_dict(net.image.state_dict())
    for p in teacher.parameters():p.requires_grad_(False)
    optim=torch.optim.AdamW([dict(params=net.image.parameters(),lr=.00006),dict(params=net.actor.parameters(),lr=.000018),
                              dict(params=net.clock.parameters(),lr=.0003)],weight_decay=.0002)
    b=Blocks(Bank(root,spec['train'],'dino'));val=Blocks(Bank(root,spec['validation'],'dino'));gen=torch.Generator(device='cuda').manual_seed(seed+2371)
    gtest=val.get(torch.arange(0,120,5,device='cuda'),lang);initial=gradient_test(net,gtest,teacher,threshold)
    best=float('inf');scores={}
    for update in range(1,3001):
        net.train();pack=b.get(torch.randint(len(b.keys),(24,),device='cuda',generator=gen),lang)
        cost,s,z=net(*pack);obj,_=loss(pack[0],cost,s,z,teacher,threshold)
        optim.zero_grad(set_to_none=True);obj.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optim.step()
        if update%500==0:print(variant,seed,update,float(obj.detach()),flush=True)
        if update%1000==0:
            entry=measure(net,val,lang,threshold,True);scores[update]=entry
            if entry['chosen']<best:
                winner=update;best=entry['chosen'];tmp=path.with_suffix('.part');torch.save(dict(weights=net.state_dict(),threshold=entry['threshold'],variant=variant),tmp);tmp.replace(path)
    ck=torch.load(path,weights_only=True);net.load_state_dict(ck['weights']);final=gradient_test(net,gtest,teacher,threshold)
    del b,val,gtest
    unseen=Blocks(Bank(root,spec['unseen'],'dino'));external=measure(net,unseen,lang,ck['threshold'],False)
    atomic(js,dict(seed=seed,variant=variant,weights=digest(path),sources=hashes,protocol=digest(Path(__file__).with_name('JOINT.md')),
                   source_code=digest(Path(__file__)),updates=3000,blocks=72000,plans_evaluated=720000,
                   init_gradient_check=initial,trained_gradient_check=final,chosen=winner,validation=scores,unseen=external))


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--variant',choices=VARIANTS);p.add_argument('--seed',type=int,choices=(11,22,33))
    a=p.parse_args();spec=json.loads((ROOT/'data/design.json').read_text())['splits'];lang=language(ROOT);torch.set_float32_matmul_precision('high')
    for seed in ([a.seed] if a.seed else (11,22,33)):
        for variant in ([a.variant] if a.variant else VARIANTS):train(ROOT,variant,seed,spec,lang)


if __name__=='__main__':main()
