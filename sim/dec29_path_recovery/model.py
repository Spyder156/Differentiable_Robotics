"""Causal source histories, full-dimensional signed changes and future-observation readouts."""
import torch
from torch import nn
from torch.nn import functional as F

KINDS=('direct','signed2','full_tangent','forecast_direct','forecast_tangent')
STAGES=(31,33,35,38)
D=64

class Gate(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.obs=nn.Sequential(nn.Linear(559,96),nn.GELU(),nn.Linear(96,D))
        self.mix=nn.GRU(D*2,D,batch_first=True);self.norm=nn.LayerNorm(D)
        if kind=='signed2':
            self.plane=nn.Linear(D,2)
        else:
            ij=torch.triu_indices(D,D,1);self.register_buffer('ij',ij)
            self.pairs=nn.Linear(ij.shape[1],16)
            self.read=nn.Sequential(nn.Linear(4*D+16+6,64),nn.GELU(),nn.Linear(64,1),nn.Tanh())
        if kind.startswith('forecast'):
            self.forecast=nn.Sequential(nn.Linear(D,96),nn.GELU(),nn.Linear(96,D))
            # Fixed source-independent basis anchors velocity targets to measured images and state.
            gen=torch.Generator().manual_seed(29031)
            self.register_buffer('anchor',torch.linalg.qr(torch.randn(559,D,generator=gen)).Q)
    def hidden(self,x):
        o=self.obs(x);v=torch.diff(o,dim=1,prepend=o[:,:1])
        return self.norm(o+self.mix(torch.cat([o,v],-1))[0])
    def read_triples(self,old,middle,current):
        if self.kind=='signed2':
            a=F.normalize(self.plane(middle)-self.plane(old),dim=-1,eps=1e-5)
            b=F.normalize(self.plane(current)-self.plane(middle),dim=-1,eps=1e-5)
            return a[...,0]*b[...,1]-a[...,1]*b[...,0]
        i,j=self.ij
        if self.kind in ('full_tangent','forecast_tangent'):
            a=middle-old;b=current-middle
            ua=F.normalize(a,dim=-1,eps=1e-5);ub=F.normalize(b,dim=-1,eps=1e-5)
            # Retain all 2,016 oriented coordinate planes, not a single signed angle.
            pair=ua[...,i]*ub[...,j]-ua[...,j]*ub[...,i]
            mag=torch.stack([a.norm(dim=-1),b.norm(dim=-1),(b-a).norm(dim=-1),(ub-ua).norm(dim=-1),(ua*ub).sum(-1),b.norm(dim=-1)-a.norm(dim=-1)],-1)
            pieces=[a,b,b-a,ub-ua,self.pairs(pair),mag]
        else:
            pair=middle[...,i]*current[...,j]
            mag=torch.stack([old.mean(-1),middle.mean(-1),current.mean(-1),old.norm(dim=-1),middle.norm(dim=-1),current.norm(dim=-1)],-1)
            pieces=[old,middle,current,middle*current,self.pairs(pair),mag]
        return self.read(torch.cat(pieces,-1)).squeeze(-1)
    def forward(self,x,with_forecast=False):
        h=self.hidden(x);t=torch.as_tensor(STAGES,device=x.device)
        if self.kind.startswith('forecast'):
            delta=self.forecast(h);score=self.read_triples(h[:,t-2],h[:,t],h[:,t]+delta[:,t])
            if with_forecast:
                target=.6*(h[:,2:]-h[:,:-2]).detach()+.4*((x[:,2:]-x[:,:-2])@self.anchor).clamp(-5,5)
                return score,F.smooth_l1_loss(delta[:,:-2],target)
        else:score=self.read_triples(h[:,t-4],h[:,t-2],h[:,t])
        return (score,h.new_zeros(())) if with_forecast else score

def losses(score,pay,forecast):
    advantage=pay[:,1:]-pay[:,:1]
    # The expected utility of a path includes its first stop or its final continue.
    hazard=torch.sigmoid(3*(score-.15))
    survive=torch.cumprod(1-hazard,dim=1)
    prob=hazard*torch.cat([torch.ones_like(survive[:,:1]),survive[:,:-1]],dim=1)
    realized=survive[:,-1]*pay[:,0]+(prob*(pay[:,1:]-.15)).sum(1)
    return F.mse_loss(score,advantage)-.5*realized.mean()+.35*forecast

def norm(x,mu,sd):
    return ((x-mu)/sd).clamp(-8,8)

