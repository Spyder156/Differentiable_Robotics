"""Task-conditioned appearance path in either the native or whitened coordinate metric."""
import torch
from torch import nn
from torch.nn import functional as F
from model import CONTEXT,MAX,TICKS,Segmental


class MetricMotor(Segmental):
    def __init__(self,lang_dim,scales):
        super().__init__(nn.Identity(),lang_dim)
        self.register_buffer('scales',scales.reshape(-1))
        self.residual=nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Linear(32,17*32,bias=False))
        nn.init.zeros_(self.residual[-1].weight)
        self.direct=nn.Linear(17*32,1)

    def token(self,x,q,prev,language):
        return torch.cat((self.view(x.flatten(-2)),q,prev,language),-1)

    def enriched(self,x,h):
        return x.flatten(-2)+self.residual(h)

    def score(self,u,kind):
        if kind in ('direct','fixed'):
            signal=self.direct(u).squeeze(-1).tanh()
        else:
            v=u.diff(dim=1)
            if kind=='native':v=v*self.scales
            elif kind!='whitened':raise ValueError(kind)
            angle=1-F.cosine_similarity(v[:,:-1],v[:,1:],dim=-1,eps=1.e-6)
            signal=torch.cat((torch.zeros_like(u[:,:2,0]),angle-1.),1)
        return self.bias+self.gain*signal

    def outputs(self,x,q,previous,words,kind):
        language=self.goal(words)[:,None].expand(-1,x.size(1),-1)
        h=self.mix(self.token(x,q,previous,language))[0]
        u=self.enriched(x,h)
        motor=self.motor(h[:,CONTEXT:]).reshape(-1,TICKS,MAX,7)
        return motor,self.score(u,kind)[:,CONTEXT:],u[:,:,:32]


def scales(projection,source):
    import numpy as np
    i={'raw':0,'inertia':2}[source]
    with np.load(projection) as data:
        s=[1/np.linalg.norm(data['basis'+str(j)],axis=0) for j in (i,i+1)]
    out=torch.from_numpy(np.concatenate([s[0][None],np.tile(s[1],(16,1))],axis=0)).float()
    return out/out.square().mean().sqrt()
