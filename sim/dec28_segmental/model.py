"""Exact marginal over feasible four-chunk futures with a causal observation hazard."""
import itertools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TICKS=32
CHUNKS=4
MIN=4
MAX=12
CONTEXT=4


def allowed(start,remaining):
    return max(MIN,TICKS-start-MAX*(remaining-1)),min(MAX,TICKS-start-MIN*(remaining-1))


def partitions():
    lengths=[l for l in itertools.product(range(MIN,MAX+1),repeat=CHUNKS) if sum(l)==TICKS]
    start=np.zeros((len(lengths),CHUNKS),np.int64)
    stop=np.zeros((len(lengths),TICKS),np.float32);cont=stop.copy()
    for i,length in enumerate(lengths):
        t=0
        for k,l in enumerate(length):
            start[i,k]=t
            lo,hi=allowed(t,CHUNKS-k)
            if k+1<CHUNKS:
                for age in range(lo,l):
                    cont[i,t+age]=1
                if l<hi:stop[i,t+l]=1
            t+=l
    return tuple(torch.from_numpy(x) for x in (start,np.array(lengths)-1,stop,cont))


class Segmental(nn.Module):
    def __init__(self,encoder,lang_dim):
        super().__init__();self.encoder=encoder
        self.view=nn.Sequential(nn.Linear(17*32,96),nn.LayerNorm(96),nn.GELU())
        self.goal=nn.Sequential(nn.Linear(lang_dim,32),nn.LayerNorm(32),nn.GELU())
        self.mix=nn.GRU(96+32+8+7,128,batch_first=True)
        self.motor=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,192),nn.GELU(),nn.Linear(192,MAX*7))
        self.plane=nn.Linear(128,2)
        self.bias=nn.Parameter(torch.tensor(-1.4))
        self.gain=nn.Parameter(torch.tensor(2.))
        for name,val in zip(('starts','lengths','stops','continues'),partitions()):
            self.register_buffer(name,val,persistent=False)

    def state(self,x,q,previous,words):
        z=self.encoder(x)
        v=self.view(z.flatten(-2))
        lang=self.goal(words)[:,None].expand(-1,v.shape[1],-1)
        h=self.mix(torch.cat([v,q,previous,lang],-1))[0]
        return h,z[:,:,0]

    def hazard(self,h,kind):
        plane=self.plane(h)
        if kind=='signed':
            v=F.normalize(plane[:,1:]-plane[:,:-1],dim=-1,eps=1.e-4)
            turn=v[:,:-1,0]*v[:,1:,1]-v[:,:-1,1]*v[:,1:,0]
            score=torch.cat((torch.zeros_like(plane[:,:2,0]),turn),1)
        else:score=plane.mean(-1).tanh()
        return self.bias+self.gain*score

    def outputs(self,x,q,previous,words,kind):
        h,z=self.state(x,q,previous,words)
        motor=self.motor(h[:,CONTEXT:]).reshape(-1,TICKS,MAX,7)
        return motor,self.hazard(h,kind)[:,CONTEXT:],z

    def costs(self,motor,target):
        steps=torch.arange(TICKS,device=target.device)[:,None]+torch.arange(MAX,device=target.device)
        target=target[:,steps.clamp(max=TICKS-1)]
        prefix=F.smooth_l1_loss(motor,target,reduction='none').mean(-1).cumsum(-1)
        return prefix[:,self.starts,self.lengths].sum(-1)/TICKS

    def log_prior(self,hazard):
        return F.logsigmoid(hazard)@self.stops.T+F.logsigmoid(-hazard)@self.continues.T


def online_starts(hazard,kind):
    if kind=='fixed':return [0,8,16,24]
    starts=[0]
    for remaining in (4,3,2):
        base=starts[-1];lo,hi=allowed(base,remaining);survival=1.
        for age in range(lo,hi):
            survival*=1-float(hazard[base+age])
            if survival<=.5:break
        else:age=hi
        starts.append(base+age)
    return starts


if __name__=='__main__':
    starts,lengths,stops,cont=partitions()
    for s in (0,1,2):
        torch.manual_seed(s);g=torch.randn(3,TICKS)
        p=F.logsigmoid(g)@stops.T+F.logsigmoid(-g)@cont.T
        torch.testing.assert_close(p.exp().sum(1),torch.ones(3))
        for x in g.sigmoid():
            cuts=online_starts(x,'signed')
            assert len(cuts)==4 and min(np.diff(cuts+[32]))>=4 and max(np.diff(cuts+[32]))<=12
    print('489 complete causal paths sum to unit probability')
