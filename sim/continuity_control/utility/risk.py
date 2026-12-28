"""Predict relative ACT plan cost from a causal camera/proprioception history."""
import torch
from torch import nn
from torch.nn import functional as F
GAINS=(0.,.05,.15,.35,.65,1.)
class RiskRouter(nn.Module):
    def __init__(self):
        super().__init__();self.pos=nn.Parameter(torch.randn(17,8)*.03)
        self.cells=nn.Sequential(nn.Linear(32*3+3+8,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,40))
        self.lang=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,48),nn.SiLU())
        self.attn=nn.Linear(48,2*40);self.body=nn.Sequential(nn.Linear(23,32),nn.LayerNorm(32),nn.SiLU())
        self.frame=nn.Sequential(nn.Linear(40*4+48+32,96),nn.LayerNorm(96),nn.SiLU());self.gru=nn.GRU(96,96,batch_first=True)
        self.head=nn.Sequential(nn.Linear(96,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,len(GAINS)))
        self.register_buffer('prior',torch.zeros(len(GAINS)));self.register_buffer('spread',torch.tensor(.025))
        self.register_buffer('qscale',torch.tensor([2.,2.,2.,.35,.35,.35,25.,25.]));self.register_buffer('dqscale',torch.tensor([100.,100.,100.,6.,6.,6.,160.,160.]))
        nn.init.zeros_(self.head[-1].bias);nn.init.zeros_(self.head[-1].weight)
    def forward(self,hist,lang,mode):
        x,e,old,q,oldq,prev=hist;r=x-e;d=x-old;n=lambda a:F.normalize(a,dim=-1,eps=1e-6)
        sums=[torch.log1p(v.square().mean(-1,keepdim=True).sqrt())for v in (x,r,d)]
        v=self.cells(torch.cat([F.layer_norm(x,(32,)),n(r),n(d),*sums,self.pos.expand(*x.shape[:-2],17,8)],dim=-1))
        l=self.lang(lang);probe=self.attn(l).reshape(-1,2,40);w=(torch.einsum('bthc,bjc->btjh',v,probe)/(40**.5)).softmax(-1)
        observed=torch.cat([q*self.qscale,(q-oldq)*self.dqscale,prev],dim=-1).clamp(-8,8)
        if mode=='visual':observed=torch.zeros_like(observed)
        body=self.body(observed);f=self.frame(torch.cat([v[:,:,0],v.mean(2),(w@v).flatten(-2),l[:,None].expand(-1,x.size(1),-1),body],dim=-1))
        cost=self.head(self.gru(f)[0][:,-1]);return self.prior+self.spread*(cost-cost.mean(-1,keepdim=True))
