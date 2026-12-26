"""Causal two-call clock with geometric or scalar credit and optional episodic adaptation."""
import torch
from torch import nn
from torch.nn import functional as F

PHASES=tuple(range(6,15))


class Clock(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.stem=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,96),nn.GELU())
        self.memory=nn.GRU(96,96,batch_first=True)
        self.trajectory=nn.Linear(96,48)
        self.normal=nn.Linear(96,48)
        self.direct=nn.Sequential(nn.Linear(96+48,96),nn.GELU(),nn.Linear(96,1))
        self.offset=nn.Parameter(torch.tensor(-2.));self.scale=nn.Parameter(torch.tensor(1.8))
        self.phase=nn.Embedding(20,1);nn.init.zeros_(self.phase.weight)
        # Native episodic training updates the same clock via these causal contextual residuals.
        self.modulate=nn.Linear(96,1);self.modulate.weight.data.zero_();self.modulate.bias.data.zero_()

    def forward(self,obs):
        h,_=self.memory(self.stem(obs));v=self.trajectory(h)
        if self.kind=='signed':
            u=F.normalize(v[:,1:]-v[:,:-1],dim=-1,eps=1e-5)
            rot=(u[:,1:]-u[:,:-1])*F.normalize(self.normal(h[:,1:-1]),dim=-1,eps=1e-5)
            val=F.pad(rot.sum(-1),(2,0))*self.scale.exp().clamp(max=18)+self.offset
        else:val=self.direct(torch.cat([h,v],-1)).squeeze(-1)+self.offset
        # A scalar output cannot replace the turn in the geometric clock; episodic adaptation
        # changes its positive gain, while the free clock has a direct modulation.
        mod=self.modulate(h.detach()).squeeze(-1)
        if self.kind=='signed':val=(val-self.offset)*(1+.45*torch.tanh(mod))+self.offset
        else:val=val+mod
        return val+self.phase.weight[:obs.shape[1],0]


def probabilities(logits):
    h=torch.sigmoid(logits[:,6:14]);surv=F.pad(torch.cumprod(1-h,1),(1,0),value=1)
    return torch.cat([h,torch.ones_like(h[:,:1])],1)*surv


def decisions(logits,threshold=0.):
    use=logits[:,6:15]>threshold
    use[:,-1]=True
    return use.float().argmax(1)
