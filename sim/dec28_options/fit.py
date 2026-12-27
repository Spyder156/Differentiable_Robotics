"""Fit scene-conditioned feedback chunks using exact causal execution risk."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from model import CONTEXT,TICKS,online_starts
from options import OptionPolicy,specification
from straight_model import VisualEncoder
from train import Bank,freeze


def save(p,obj):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(obj,indent=1,allow_nan=False));tmp.replace(p)


@torch.no_grad()
def validate(net,bank,stats,lang,kind,feedback):
    rng=np.random.default_rng(9117);rows=[]
    for st in range(0,len(bank.rows),24):
        ix=np.arange(st,min(st+24,len(bank.rows)));off=[rng.integers(bank.size[i]-CONTEXT-TICKS+1) for i in ix]
        x,q,previous,goal,target=bank.read(ix,np.asarray(off),stats,lang)
        motor,g,z=net.sequence(x,q,previous,goal,kind,feedback);probs=g.sigmoid().cpu().numpy()
        y=motor.cpu().numpy();target=target.cpu().numpy()
        for j,i in enumerate(ix):
            v={}
            for clock,stops in [('learned',online_starts(probs[j],kind)),('fixed',[0,8,16,24])]:
                a=np.concatenate([y[j,a,:b-a] for a,b in zip(stops,stops[1:]+[32])])
                v[clock]=float(abs(a-target[j]).mean())
            rows.append(dict(episode=bank.rows[i]['id'],task=int(bank.task[i]),**v))
    return rows


def run(root,source,text):
    plan=specification();freeze(root/'protocol.json',plan)
    d=json.loads((source/'design.json').read_text())['splits']
    banks={n:Bank(source,d[n]) for n in ('train','validation','unseen')};tr=banks['train']
    with np.load(text) as f:
        words=torch.as_tensor(f['tokens'],device='cuda').float();mask=torch.as_tensor(f['mask'],device='cuda').bool()
        language=(words*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True)
    dest=root/'models';dest.mkdir(exist_ok=True)
    for seed in plan['seeds']:
        path=root/'source'/f'fixed_{seed}.pt';ck=torch.load(path,map_location='cuda',weights_only=True);stats=ck['stats']
        for arm in ('signed_live','direct_live','fixed_live','signed_open'):
            label=f'{arm}_{seed}';receipt=dest/(label+'.json');target=dest/(label+'.pt')
            if receipt.is_file():continue
            kind=arm.split('_')[0];feedback=arm.endswith('_live')
            torch.manual_seed(seed);rng=np.random.default_rng(7736+seed)
            net=OptionPolicy(VisualEncoder(False),language.size(-1)).cuda()
            transplant={k:v for k,v in ck['weights'].items() if k.split('.')[0] in {'view','encoder','goal','mix'}}
            net.load_state_dict(transplant,strict=False)
            opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':3e-5},
                         {'params':[p for n,p in net.named_parameters() if not n.startswith('encoder.')],'lr':.00035}],weight_decay=.005)
            index=torch.all(net.lengths==7,dim=1).nonzero().flatten();tic=time.monotonic();audit=[];losses=[]
            for step in range(1,plan['steps']+1):
                ids=rng.integers(len(tr.rows),size=32);off=(rng.random(len(ids))*(tr.size[ids]-CONTEXT-TICKS+1)).astype(int)
                x,q,prev,go,truth=tr.read(ids,off,stats,language)
                motor,g,token=net.sequence(x,q,prev,go,kind,feedback);cost=net.costs(motor,truth)
                if kind=='fixed':loss=cost[:,index].mean()
                else:
                    prob=net.log_prior(g).exp();loss=(prob*cost).sum(1).mean()
                    if step in (1,1000,plan['steps']):
                        grads=torch.autograd.grad((prob*cost.detach()).sum(1).mean(),[net.encoder.lift.weight,net.mix.weight_ih_l0,net.plane.weight],retain_graph=True)
                        audit.append([step]+[float(g.norm()) for g in grads])
                if not torch.isfinite(loss):raise ValueError(label)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
                if step%1000==0:
                    losses.append([step,float(loss.detach())]);print(label,step,losses[-1][-1],round(time.monotonic()-tic,1),flush=True)
            net.eval();val={k:validate(net,banks[k],stats,language,kind,feedback) for k in ('validation','unseen')}
            tmp=target.with_suffix('.partial');torch.save(dict(weights=net.state_dict(),stats=stats,lang_dim=language.size(-1),arm=arm,seed=seed),tmp);tmp.replace(target)
            save(receipt,dict(arm=arm,seed=seed,initial=sha256(path.read_bytes()).hexdigest(),weights=sha256(target.read_bytes()).hexdigest(),
                         timing_gradient=audit,losses=losses,seconds=time.monotonic()-tic,imitation=val))
    (root/'fits.complete').write_text('12 fits\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('source',type=Path);p.add_argument('text',type=Path)
    a=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(a.root,a.source,a.text)
