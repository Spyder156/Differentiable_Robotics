"""Restore raw camera innovation while retaining the continuously filtered visual stream."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

class InnovationGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.position=nn.Parameter(torch.randn(17,6)*.025)
        self.visual=nn.Sequential(nn.Linear(103,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,32))
        self.sensor=nn.Sequential(nn.Linear(23,24),nn.LayerNorm(24),nn.SiLU(),nn.Linear(24,20))
        self.read=nn.Sequential(nn.Linear(32*2+20+6,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.read[-1].weight);nn.init.zeros_(self.read[-1].bias)
        self.intercept=nn.Parameter(torch.tensor(-2.1972246))
        self.register_buffer('qscale',torch.tensor([2.,2.,2.,.35,.35,.35,25.,25.]))
        self.register_buffer('dqscale',torch.tensor([100.,100.,100.,6.,6.,6.,160.,160.]))
    def forward(self,x,ema,prior,q,qp,previous,mode):
        if mode=='constant':return torch.sigmoid(self.intercept).expand(*x.shape[:-1],1)
        residual=x-ema;difference=x-prior
        l=lambda v:v.square().mean(-1,keepdim=True).sqrt()
        n=lambda v:F.normalize(v,dim=-1,eps=1e-5)
        norms=[torch.log1p(l(x)),torch.log1p(l(residual)),torch.log1p(l(difference)),torch.sum(n(residual)*n(difference),dim=-1,keepdim=True),torch.log1p(l(ema)),torch.log1p(l(prior)),(x*prior).mean(-1,keepdim=True).clamp(-5,5)]
        v=self.visual(torch.cat([F.layer_norm(x,(32,)),n(residual),n(difference),*norms],dim=-1))
        sensor=torch.cat([q*self.qscale,(q-qp)*self.dqscale,previous],dim=-1).clamp(-8,8)
        if mode=='visual':sensor=torch.zeros_like(sensor)
        pr=self.sensor(sensor)[...,None,:].expand(*v.shape[:-1],20)
        pos=self.position.expand(*v.shape[:-2],17,6)
        context=v.mean(-2,keepdim=True).expand_as(v)
        return torch.sigmoid(self.intercept+self.read(torch.cat([v,context,pr,pos],dim=-1)))
