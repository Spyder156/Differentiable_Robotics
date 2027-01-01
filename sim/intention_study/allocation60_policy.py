"""Causal budget allocation implemented by counting feasible future gap compositions."""
from functools import lru_cache
from collections import deque
import copy
import math
import numpy as np
import torch
from torch import nn
from queue_clock_policy import ClockHead
from return_gate_policy import uniform

@lru_cache(maxsize=None)
def compositions(total,parts):
    if parts==0:return int(total==0)
    if not parts<=total<=20*parts:return 0
    return sum(compositions(total-g,parts-1) for g in range(1,21))

@lru_cache(maxsize=None)
def options(phase,age,remaining):
    """Count complete legal calendars if we open now or continue the active plan."""
    last=phase-age
    if remaining==0:
        return 0,int(60-last<=20)
    n_open=compositions(60-phase,remaining) if 1<=age<=20 else 0
    n_wait=sum(compositions(60-last-g,remaining) for g in range(age+1,21))
    assert n_open+n_wait>0,(phase,age,remaining)
    return n_open,n_wait

def audit_schedule(launch,n):
    launch=np.asarray(launch,int)
    assert n>0 and len(launch)>0 and launch[0]==0 and np.all(np.diff(launch)>0)
    assert np.all(np.diff(launch)<=20) and n-launch[-1]<=20
    allcal=[]
    for start in range(0,n,60):
        ph=launch[(launch>=start)&(launch<start+60)]-start
        assert ph[0]==0 and len(ph)<=6
        if start+60<=n:
            gaps=np.diff(np.r_[ph,60])
            assert len(ph)==6 and np.all((1<=gaps)&(gaps<=20))
            allcal.append(ph.tolist())
        else:
            remaining=6-len(ph);age=n-start-ph[-1]
            if remaining:
                assert sum(compositions(60-int(ph[-1])-g,remaining) for g in range(int(age),21))>0
            else:assert 60-ph[-1]<=20
    return allcal

class Evidence(ClockHead):
    def __init__(self,motor,mode,seed):
        super().__init__(motor,mode,seed)
        self.resource=nn.Linear(3,96,bias=False)
        nn.init.zeros_(self.resource.weight)

    def score(self,nine,held,budget):
        return self.raw(nine,held+self.resource(budget))+self.offset

class AllocationGate(nn.Module):
    def __init__(self,motor,mode,seed):
        super().__init__()
        self.current=Evidence(motor,mode,seed)
        self.initial=copy.deepcopy(self.current).eval().requires_grad_(False)

    def logits(self,nine,held,budget,prior):
        evidence=self.current.score(nine,held,budget)-self.initial.score(nine,held,budget)
        return prior+evidence.clamp(-8,8)

class AllocationPolicy:
    def __init__(self,motor,head,device,sigma,noise_seed,clock='live',donors=None):
        assert sigma==0. and motor.kind=='command'
        self.motor=motor;self.head=head;self.seed=noise_seed;self.clock=clock;self.donors=donors;self.hist=deque(maxlen=12);self.tick=-1

    @torch.inference_mode()
    def step_base(self,h,tick):
        assert tick==self.tick+1
        self.tick=tick;self.hist.append(h);full=torch.stack(list(self.hist))[None]
        history=torch.stack(([self.hist[0]]*9+list(self.hist))[-9:])[None]
        phase=tick%60;self.hazard_record=None;self.open_record=None
        if phase==0:
            self.remaining=6;launch=True
            if self.clock=='donor':self.calendar=self.donors[int(uniform(self.seed,tick//60,'alloc60-donor')*len(self.donors))]
        else:
            age=tick-self.open_tick
            op,wait=options(phase,age,self.remaining)
            if self.clock=='fixed':launch=(phase%10==0)
            elif self.clock=='donor':launch=phase in self.calendar
            elif self.clock=='live':
                if op and wait:
                    budget=h.new_tensor([[age/20,self.remaining/5,phase/60]])
                    lp=math.log(op/wait)
                    logit=float(self.head.logits(history,self.token[None],budget,h.new_tensor([lp]))[0])
                    launch=uniform(self.seed,tick,'alloc60-open') < 1/(1+math.exp(-logit))
                    self.hazard_record=(history[0].cpu().numpy(),self.token.cpu().numpy(),logit,int(launch),tick,budget[0].cpu().numpy(),lp)
                else:launch=bool(op)
            else:raise ValueError(self.clock)
            assert op if launch else wait
        if launch:
            self.remaining-=1
            observed=self.motor.mix(full)[0,-1]
            self.token,plan=self.motor.open(observed);self.plan=self.motor.native(plan).cpu().numpy();self.open_tick=tick
            token=self.token.cpu().numpy();self.open_record=(history[0,-5:].cpu().numpy(),token,token)
        age=tick-self.open_tick
        assert 0<=age<20
        return self.plan[age].copy(),dict(start=launch,age=age,token=self.token.cpu().numpy(),plan=self.plan)

def update(head,opt,rows,device):
    from torch.nn import functional as F
    from return_update import vector_norm
    records=[];adv=[];pairs=[];calendars=[]
    for cid in sorted({i for i,_ in rows}):
        pair=[rows[cid,j] for j in (0,1)]
        assert np.array_equal(pair[0]['start'],pair[1]['start'])
        goals=[int(r['goal']) for r in pair];pairs.append(dict(id=cid,goals=goals))
        for j,r in enumerate(pair):
            records.append(r);adv.extend([goals[j]-goals[1-j]]*len(r['candidate']))
            calendars.extend(audit_schedule(r['launch'],int(r['steps'])))
    def pack(k):return torch.as_tensor(np.concatenate([r[k] for r in records]),device=device,dtype=torch.float32)
    h,token,bud,prior,oldlog,event=(pack(k) for k in ('h9','held','budget','prior','old_logit','event'))
    adv=torch.tensor(adv,device=device,dtype=torch.float32)
    params={n:p for n,p in head.current.named_parameters() if p.requires_grad}
    def logits():return torch.cat([head.logits(h[i:i+256],token[i:i+256],bud[i:i+256],prior[i:i+256]) for i in range(0,len(h),256)])
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():before=logits().detach()
    error=float((before-oldlog).abs().max());assert error<3e-4,error
    for i in range(0,len(h),256):
        sl=slice(i,i+256);l=head.logits(h[sl],token[sl],bud[sl],prior[sl])
        (F.binary_cross_entropy_with_logits(l,event[sl],weight=adv[sl],reduction='sum')/(len(rows)*30)).backward()
    grad={key:vector_norm(p.grad for n,p in params.items() if (n==key or n.startswith(key+'.')) and p.grad is not None) for key in ('motion','path','reference','resource','offset')}
    assert np.isfinite(list(grad.values())).all()
    saved={n:p.detach().clone() for n,p in params.items()};scale=kl=0.
    if any(grad.values()):
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.);opt.step()
        with torch.no_grad():
            proposed={n:p.detach().clone() for n,p in params.items()}
            for i in range(8):
                s=2**(-i)
                for n,p in params.items():p.copy_(torch.lerp(saved[n],proposed[n],s))
                after=logits()
                kl=float((F.binary_cross_entropy_with_logits(after,before.sigmoid(),reduction='none')-F.binary_cross_entropy_with_logits(before,before.sigmoid(),reduction='none')).mean())
                if kl<=.02:scale=s;break
            if not scale:
                for n,p in params.items():p.copy_(saved[n])
                kl=0.
    return dict(pairs=pairs,opposite=sum(a['goals'][0]!=a['goals'][1] for a in pairs),goals=sum(sum(a['goals']) for a in pairs),episodes=len(rows),
            steps_with_choice=len(h),voluntary_renewals=int(event.sum()),source_calendars=calendars,gradient=grad,step_scale=scale,bernoulli_kl=kl,
            max_logit_replay_error=error,mixer_parameter_change=vector_norm(p-saved[n] for n,p in params.items() if n.startswith('motion.')))
