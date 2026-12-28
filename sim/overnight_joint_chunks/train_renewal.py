"""Train free-running chunk boundaries and ordered proposals together at a specified query rate."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data import Bank
from joint import JointActor,SEEDS
from renewal import LENGTH,MAX_AGE,MIN_AGE,WARMUP,NAMES,marginal
from protocol import sha

def register(root):
    dest=root/'renewal_protocol.json'
    cases=[dict(suite=s,task=i,init=j) for s in ('spatial','object','goal','10') for i in range(10) for j in (5,41)]
    spec=dict(cases=cases,rules=NAMES,seeds=SEEDS,steps=3600,batch=12,checks=[900,1800,2700,3600],
       source='All rules start from the exact same source-selected fixed6 motor for each fit seed. Same minibatches, inputs and losses. Controls within a proposal remain ordered. Every boundary changes the distribution of the complete executed path.',
       method='At every native tick an action chunk of age 2 through 9 may stop. At age 10 its ten commands are exhausted. Pure geometry takes the full-dimensional local tangent change. Integral geometry accumulates those measured turns since the last issue. The direct gate reads the current enriched state and its change. There are no periodic anchor queries for learned rules.',
       optimization='Exactly marginalize the latest proposal age and all permitted segmentations through 22 observed decision times. Train on the ordered executed action loss after a 10-step warmup. A dual variable and quadratic penalty target one plan per six controls. Calibrate one offset per checkpoint on source-validation observations to select a common expected query rate. Select lowest calibrated validation action loss. Runtime uses causal random draws and actual decisions. Report realized rate and goals together.',
       main='Complete all 40 tasks at two independent fresh starts, with three source fits. Paired direct vs pure geometric vs integral geometric vs a fixed six-step controller under common source training budget. Random source-duration control on the identical pure-geometry motor. Same uniform draws by task/start/absolute tick across all learned schedules.',
       time='Recorded native control ticks. No future observation, target pose, success or episode identity enters the mixer.')
    if dest.exists():assert json.loads(dest.read_text())==json.loads(json.dumps(spec))
    else:dest.write_text(json.dumps(spec,indent=2)+'\n')
    return spec

def eligible(bank,split,length=LENGTH):
    lo,hi=bank.ranges[split];t=torch.arange(lo,hi,device='cuda')
    return t[t+length-1<=bank.fields['end'][t]]
def fields(net,bank,t,length=LENGTH):
    horizon=net.cfg.horizon
    d=bank.fields;step=torch.arange(length,device=t.device);age=torch.arange(horizon,device=t.device)
    clock=t[:,None]+step;s=clock.flatten()
    hist=(s[:,None]+torch.arange(1-net.cfg.history,1,device=t.device)).maximum(d['begin'][s,None])
    tick=hist-d['begin'][s,None];prev=d['action'][(hist-1).clamp_min(0)]*(tick>0)[...,None]
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        m,z=net.observe(d['visual'][hist].float(),d['pose'][hist],prev,tick,bank.language[d['task'][s]])
        score,bend=net.hazard(m,z);u=net.plan(m)[0].float().reshape(len(t),length,horizon,7)
    target_index=clock[:,:,None]+age;end=d['end'][t,None,None]
    valid=target_index<=end
    y=(d['action'][target_index.minimum(end)]-net.am)/net.astd
    cost=F.smooth_l1_loss(u,y,reduction='none').mean(-1)
    return cost,score.float().reshape(len(t),length),bend.float().reshape(len(t),length),(cost*valid).sum()/valid.sum()

@torch.no_grad()
def validate(net,bank,t,rule,length=LENGTH,interval=6,warm=WARMUP):
    net.eval();results=[]
    for v in t.split(12):
        results.append(fields(net,bank,v,length)[:3])
    cost,score,bend=[torch.cat(k) for k in zip(*results)]
    def measure(offset):
        loss,q,d,_=marginal(cost,score+offset,bend,rule,net.cut_bias+offset,net.cut_gain,warm=warm,fixed_interval=interval)
        return float(loss),float(q),(d/d.sum().clamp_min(1)).tolist()
    low,high=-8.,8.
    for _ in range(16):
        mid=(low+high)/2
        if measure(mid)[1]<1/interval:low=mid
        else:high=mid
    offset=0. if rule=='fixed' else (low+high)/2
    loss,q,d=measure(offset)
    return dict(loss=loss,query_rate=q,durations=d,offset=offset,windows=len(t))

def main(root):
    spec=register(root);torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    bank=Bank(root,('train','validation'));tr=eligible(bank,'train');va=eligible(bank,'validation')[::37]
    output=root/'renewal_models';output.mkdir(exist_ok=True)
    for seed in SEEDS:
        initial=root/'models'/f'fixed_{seed}.pt';initialhash=sha(initial)
        for rule in NAMES:
            tag=f'{rule}_{seed}';lock=output/(tag+'.json');checkpoint=output/(tag+'.pt')
            if lock.exists():assert sha(checkpoint)==json.loads(lock.read_text())['weight'];continue
            net=JointActor('direct' if rule=='direct' else 'turn').cuda()
            net.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True)['state'])
            opt=torch.optim.AdamW(net.parameters(),lr=.00011,weight_decay=.01,fused=True)
            gen=torch.Generator(device='cuda').manual_seed(1000+seed);dual=.02;best=1e9;hist=[]
            for i in range(1,spec['steps']+1):
                net.train();t=tr[torch.randint(len(tr),(spec['batch'],),generator=gen,device='cuda')]
                cost,score,bend,auxiliary=fields(net,bank,t)
                loss,q,_,mass=marginal(cost,score,bend,rule,net.cut_bias,net.cut_gain)
                diff=q-1/6
                obj=loss+.15*auxiliary+dual*diff+4*diff.square()
                opt.zero_grad(set_to_none=True);obj.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
                dual=float(np.clip(dual+.08*float(diff.detach()),-1.,1.))
                if i%450==0:
                    assert torch.allclose(mass,torch.ones_like(mass),atol=2e-5)
                    print(tag,i,float(loss.detach()),float(q.detach()),dual,flush=True)
                if i in spec['checks']:
                    ev=validate(net,bank,va,rule);ev['step']=i;hist.append(ev)
                    if ev['loss']<best:
                        best=ev['loss'];tmp=checkpoint.with_suffix('.part')
                        torch.save(dict(state=net.state_dict(),rule=rule,selected=ev),tmp);tmp.replace(checkpoint)
            r=dict(weight=sha(checkpoint),initial_weight=initialhash,protocol=sha(root/'renewal_protocol.json'),checks=hist)
            tmp=lock.with_suffix('.part');tmp.write_text(json.dumps(r,indent=2));tmp.replace(lock)
    (root/'renewal_fit.complete').write_text('All free-running models frozen.\n')
if __name__=='__main__':
    if sys.argv[1]=='register':register(Path(sys.argv[2]))
    else:main(Path(sys.argv[2]))
