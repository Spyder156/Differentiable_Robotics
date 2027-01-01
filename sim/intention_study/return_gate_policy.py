"""Stochastic, full-dimensional timing readouts with matched continuous state inputs."""
import copy
import math
from collections import deque
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model import D,IntentMotor
from return_policy import Issuer,ReturnPolicy


class GateIssuer(Issuer):
    def __init__(self,motor,mode,seed):
        super().__init__(motor)
        if mode not in ('signed','direct'):raise ValueError(mode)
        self.mode=mode
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127401+int(seed))
            self.plan_view=nn.Linear(D,D)
            self.path=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,D),nn.GELU(),nn.Linear(D,D))
            self.reference=nn.Linear(2*D,D)
        self.offset=nn.Parameter(torch.zeros(()))
        self.register_buffer('source_center',torch.zeros(()))
        self.register_buffer('source_scale',torch.ones(()))

    def raw(self,nine,held):
        z=IntentMotor.mix(self,nine)[...,[-5,-3,-1],:]
        c=self.plan_view(held)
        path=z+self.path(z+c.unsqueeze(-2))
        reference=F.normalize(self.reference(torch.cat((path[...,1,:],held),-1)),dim=-1,eps=1e-5)
        if self.mode=='signed':
            v,w=path[...,1,:]-path[...,0,:],path[...,2,:]-path[...,1,:]
            valid=(v.norm(dim=-1)>1e-5)&(w.norm(dim=-1)>1e-5)
            signal=(F.normalize(w,dim=-1,eps=1e-5)-F.normalize(v,dim=-1,eps=1e-5))*valid.unsqueeze(-1)
        else:
            signal=F.normalize(path[...,2,:],dim=-1,eps=1e-5)
        return math.sqrt(D)*(reference*signal).sum(-1)

    def logits(self,nine,held):
        return ((self.raw(nine,held)-self.source_center)/self.source_scale+self.offset).clamp(-8,8)


@torch.inference_mode()
def calibrate(issuer,bank,device):
    rng=np.random.default_rng(18371)
    windows,ids,ticks=[],[],[]
    for _ in range(256):
        i=int(rng.integers(len(bank.rows)));episode,_=bank.rows[i]
        start=int(rng.integers(max(1,len(episode)-19)))
        indexes=np.arange(start-8,start+20).clip(0,len(episode)-1)
        windows.append(episode[indexes]);ids.append(bank.file_ids[i]);ticks.append(start)
    h=torch.as_tensor(np.stack(windows),device=device)
    held=issuer(h[:,4:9])
    raw=torch.stack([issuer.raw(h[:,p:p+9],held) for p in range(5,15)],dim=-1)
    sd=float(raw.std(unbiased=False).clamp_min(.1));center=float(raw.mean())
    issuer.source_scale.fill_(sd);issuer.source_center.fill_(center)
    def mean_phase(off):
        hazards=torch.sigmoid(((raw-center)/sd+off).clamp(-8,8))
        survive=torch.ones_like(raw[:,0]);total=torch.zeros_like(survive)
        for j,p in enumerate(range(5,15)):
            total+=p*survive*hazards[:,j];survive=survive*(1-hazards[:,j])
        return float((total+15*survive).mean())
    lower,upper=-12.,12.
    for _ in range(40):
        middle=(lower+upper)/2
        if mean_phase(middle)>10:lower=middle
        else:upper=middle
    issuer.offset.fill_((lower+upper)/2)
    return dict(ids=ids,ticks=ticks,source_raw_mean=center,source_scale=sd,initial_offset=float(issuer.offset),expected_phase=mean_phase(float(issuer.offset)))


def uniform(seed,tick,channel):
    data=hashlib.sha256(f'{channel}/{int(seed)}/{int(tick)}'.encode()).digest()
    return (int.from_bytes(data[:8],'big')+.5)/2**64


class GatePolicy(ReturnPolicy):
    def __init__(self,model,issuer,device,sigma,noise_seed,clock='live',donors=None):
        self.clock=clock;self.clock_seed=noise_seed;self.donors=donors
        super().__init__(model,issuer,device,sigma,noise_seed)

    def reset(self):
        super().reset();self.raw=deque(maxlen=9)
        self.hazard_record=None;self.split=False;self.donor_phase=None

    @torch.inference_mode()
    def step_base(self,h,tick,force_start=None,active_override=None):
        assert force_start is None and active_override is None and tick==self.last_tick+1
        self.last_tick=tick;phase=tick%20
        self.raw.append(h)
        history=torch.stack([self.raw[0]]*(9-len(self.raw))+list(self.raw))[None]
        h5=history[:,-5:]
        observed=self.model.mix(h5)[0,-1]
        self.open_record=None;self.hazard_record=None;logit=None
        if phase==0:
            self.split=False
            if self.clock=='donor':
                self.donor_phase=int(self.donors[min(len(self.donors)-1,int(uniform(self.clock_seed,tick//20,'source-phase')*len(self.donors)))])
        launch=phase==0
        if not self.split and 5<=phase<=15:
            if self.clock=='live':
                if phase==15:launch=True
                else:
                    logit=float(self.issuer.logits(history,self.token[None])[0])
                    launch=uniform(self.clock_seed,tick,'opening')<1/(1+math.exp(-logit))
                    self.hazard_record=(history[0].cpu().numpy().copy(),self.token.cpu().numpy().copy(),logit,int(launch),tick)
            elif self.clock=='fixed':launch=phase==10
            elif self.clock=='donor':launch=phase==self.donor_phase
            else:raise ValueError(self.clock)
            if launch:self.split=True
        if launch:
            mu=self.issuer(h5)[0]
            self.token=mu+self.sigma*torch.randn(D,generator=self.rng,device='cpu').to(mu.device) if self.sigma else mu
            self.proposal=self.model.proposal_from_token(self.token);self.launch_tick=tick
            self.open_record=(h5[0].cpu().numpy().copy(),mu.cpu().numpy().copy(),self.token.cpu().numpy().copy())
        age=tick-self.launch_tick;assert 0<=age<20
        y=self.model.execute(self.token,observed,age,self.proposal)
        return self.model.native(y).cpu().numpy(),dict(start=launch,age=age,phase=phase,score=logit,
              token=self.token.cpu().numpy().copy(),plan=self.model.native(self.proposal).cpu().numpy(),
              observed=observed.cpu().numpy(),normalized_action=y.cpu().numpy())
