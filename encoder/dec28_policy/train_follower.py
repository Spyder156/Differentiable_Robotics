"""Train differentiable state forecasting and inverse dynamics from source demonstrations."""
import argparse
import json
from pathlib import Path
import torch
from train_actor import ROOT,Bank,language,atomic,digest
from follower import Follower
from policy import K


def loss(net,bank,t,lang,train):
    v,q,p,task,a,states,valid=bank.index(t);tar=(a-net.am)/net.astd
    with torch.autocast('cuda',dtype=torch.bfloat16):
        obs=net.observe(v,q,p,lang[task]);prior,pred,kl=net.plan(obs,tar if train else None,valid)
        reference=q[:,-1:]+pred.float()*net.qs
        # Goals use expert future states for inverse-dynamics supervision, and model predictions for the physical tracking loss.
        now=states[:,:-3];last=torch.cat([q[:,-2:-1],states[:,:-4]],1);grip=prior[:,:-3,6].float()
        command=net.control(reference[:,3:],now,last,grip);expert=net.control(states[:,3:],now,last,grip)
    mask=valid[:,3:];move=(command.float()-tar[:,:-3]).abs().mean(-1)
    aux=(expert.float()-tar[:,:-3]).abs().mean(-1)
    pose=((reference-states)/net.qs).abs().mean(-1)
    return ((move+.45*aux)*mask).sum()/mask.sum()+.95*(pose*valid).sum()/valid.sum()+.025*kl,move.mul(mask).sum()/mask.sum()


def fit(root,rep,seed):
    torch.manual_seed(seed);torch.set_float32_matmul_precision('high')
    ck=root/'followers';ck.mkdir(exist_ok=True);path=ck/f'{rep}_{seed}.pt';receipt=path.with_suffix('.json')
    if receipt.exists():return
    spec=json.loads((root/'data/design.json').read_text())['splits'];d=Bank(root,spec['train'],rep);val=Bank(root,spec['validation'],rep);lang=language(root)
    net=Follower().cuda()
    for k,m,s in [('q','qm','qs'),('a','am','astd')]:
        getattr(net,m).copy_(d.d[k].mean(0));getattr(net,s).copy_(d.d[k].std(0).clamp_min(.005))
    def evaluate(bank):
        net.eval();total=0.;n=0
        with torch.no_grad():
            for t in torch.arange(0,bank.n,31,device='cuda').split(96):
                _,v=loss(net,bank,t,lang,False);total+=float(v)*len(t);n+=len(t)
        return total/n
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.0003);rng=torch.Generator(device='cuda').manual_seed(seed+383)
    best=float('inf');scores={}
    for step in range(1,18001):
        if step==12001:
            for group in opt.param_groups:group['lr']=.00018
        net.train();t=torch.randint(d.n,(80,),generator=rng,device='cuda');v,_=loss(net,d,t,lang,True)
        opt.zero_grad(set_to_none=True);v.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
        if step%1000==0:print(rep,seed,step,float(v.detach()),flush=True)
        if step%4500==0:
            scores[step]=evaluate(val)
            if scores[step]<best:
                best=scores[step];winner=step;temp=path.with_suffix('.part');torch.save(net.state_dict(),temp);temp.replace(path)
    net.load_state_dict(torch.load(path,weights_only=True));del d,val
    atomic(receipt,dict(variant=rep,seed=seed,weight=digest(path),validation=scores,chosen=winner,actual_source=digest(Path(__file__)),unseen=evaluate(Bank(root,spec['unseen'],rep)),updates=18000,batch=80))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('rep');p.add_argument('seed',type=int);a=p.parse_args();fit(a.root,a.rep,a.seed)
