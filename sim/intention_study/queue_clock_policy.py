"""The sole learned decision is when to consume another deterministic frozen motor forecast."""
from collections import deque
import math

import numpy as np
import torch

from return_gate_policy import GateIssuer,uniform


class ClockHead(GateIssuer):
    def __init__(self,motor,mode,seed):
        super().__init__(motor,mode,seed)
        self.motion.requires_grad_(True)
        self.issue.requires_grad_(False)


class QueuePolicy:
    def __init__(self,model,issuer,device,sigma,noise_seed,clock='live',donors=None):
        assert model.kind=='command' and sigma==0.
        self.model=model
        self.issuer=issuer
        self.seed=noise_seed
        self.clock=clock
        self.donors=donors
        self.raw=deque(maxlen=9)
        self.motor_history=deque(maxlen=12)
        self.tick=-1

    @torch.inference_mode()
    def step_base(self,h,tick):
        assert tick==self.tick+1
        self.tick=tick
        self.raw.append(h)
        history=torch.stack([self.raw[0]]*(9-len(self.raw))+list(self.raw))[None]
        h5=history[:,-5:]
        self.motor_history.append(h)
        observed=self.model.mix(torch.stack(list(self.motor_history))[None])[0,-1]
        phase=tick%20
        self.hazard_record=self.open_record=None
        launch=phase==0
        if launch:
            self.spent=False
            if self.clock=='donor':
                self.second=int(self.donors[int(uniform(self.seed,tick//20,'donor-phase')*len(self.donors))])
        elif not self.spent and 5<=phase<=15:
            if self.clock=='live' and phase<15:
                logit=float(self.issuer.logits(history,self.token[None])[0])
                launch=uniform(self.seed,tick,'opening')<1/(1+math.exp(-logit))
                self.hazard_record=(history[0].cpu().numpy(),self.token.cpu().numpy(),logit,int(launch),tick)
            elif self.clock=='live':
                launch=True
            elif self.clock=='fixed':
                launch=phase==10
            elif self.clock=='donor':
                launch=phase==self.second
            else:
                raise ValueError(self.clock)
            if launch:self.spent=True
        if launch:
            self.token,self.raw_plan=self.model.open(observed)
            self.native_plan=self.model.native(self.raw_plan).cpu().numpy()
            self.launch_tick=tick
            token=self.token.cpu().numpy()
            self.open_record=(h5[0].cpu().numpy(),token,token)
        age=tick-self.launch_tick
        assert 0<=age<20
        return self.native_plan[age].copy(),dict(start=launch,age=age,token=self.token.cpu().numpy(),plan=self.native_plan)


def update_clock(head,optimizer,rows,device):
    from return_native import fingerprint
    from return_update import vector_norm
    from torch.nn import functional as F
    cases=sorted({k[0] for k in rows})
    records=[];advantages=[];pairs=[];phases=[]
    for cid in cases:
        siblings=[rows[cid,j] for j in range(2)];goals=[int(r['goal']) for r in siblings]
        pairs.append(dict(id=cid,goals=goals,same_initial=bool(np.array_equal(siblings[0]['start'],siblings[1]['start']))))
        for j,r in enumerate(siblings):
            records.append(r);advantages.extend([goals[j]-goals[1-j]]*len(r['candidate']))
            phases.extend(int(t)%20 for t in r['launch'] if t%20)
    def pack(k):
        return torch.as_tensor(np.concatenate([r[k] for r in records]),device=device,dtype=torch.float32)
    history,held,logged,event=(pack(k) for k in ('h9','held','old_logit','event'))
    adv=torch.as_tensor(advantages,device=device,dtype=torch.float32)
    logits=head.logits(history,held);before=logits.detach()
    error=float((before-logged).abs().max());assert error<=2e-4
    params={k:p for k,p in head.named_parameters() if p.requires_grad}
    loss=(adv*F.binary_cross_entropy_with_logits(logits,event,reduction='none')).sum()/(len(rows)*30)
    optimizer.zero_grad(set_to_none=True);loss.backward()
    grad={k:vector_norm(p.grad for name,p in params.items() if (name==k or name.startswith(k+'.')) and p.grad is not None) for k in ('motion','path','reference','plan_view','offset')}
    old={k:p.detach().clone() for k,p in params.items()}
    alpha=kl=0.
    if any(grad.values()):
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.);optimizer.step()
        proposed={k:p.detach().clone() for k,p in params.items()}
        with torch.no_grad():
            for j in range(8):
                a=2**(-j)
                for k,p in params.items():p.copy_(torch.lerp(old[k],proposed[k],a))
                after=head.logits(history,held)
                kl=float((F.binary_cross_entropy_with_logits(after,before.sigmoid(),reduction='none')-F.binary_cross_entropy_with_logits(before,before.sigmoid(),reduction='none')).mean())
                if kl<=.02:
                    alpha=a;break
            if not alpha:
                for k,p in params.items():p.copy_(old[k])
                kl=0.
    return dict(pairs=pairs,opposite=sum(x['goals'][0]!=x['goals'][1] for x in pairs),goals=sum(sum(x['goals']) for x in pairs),episodes=len(rows),
                true_candidates=len(advantages),opens=int(event.sum()),source_phase=phases,gradient=grad,step_scale=alpha,bernoulli_kl=kl,
                max_replayed_logit_error=error,head_sha=fingerprint(head),difference_norm=vector_norm(p-old[k] for k,p in params.items()))
