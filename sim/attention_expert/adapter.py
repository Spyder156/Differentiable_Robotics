"""Condition the full pi05 velocity projection on a shared, causal motion trajectory."""
import torch
from torch import nn
from torch.nn import functional as F

WIDTH=96
RANK=16

class Adapter(nn.Module):
    def __init__(self,dim,words,mode):
        super().__init__()
        self.mode=mode
        self.vision=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,WIDTH))
        self.language=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,WIDTH))
        self.sensor=nn.Linear(15,WIDTH);self.regions=nn.Parameter(torch.randn(2,4,WIDTH)*.02)
        self.spatial=nn.MultiheadAttention(WIDTH,4,batch_first=True)
        self.temporal=nn.MultiheadAttention(WIDTH,4,batch_first=True)
        self.norm=nn.LayerNorm(WIDTH)
        self.condition=nn.Sequential(nn.LayerNorm(2*WIDTH),nn.Linear(2*WIDTH,2*RANK))
        self.left=nn.Parameter(torch.randn(dim,RANK)*.005)
        self.right=nn.Parameter(torch.zeros(RANK,7))
        self.register_buffer("words",words)
        self.register_buffer("mean",torch.zeros(15));self.register_buffer("std",torch.ones(15))

    def context(self,v,s,t):
        if self.mode=="current":
            v=v[:,-1:].expand(-1,5,-1,-1,-1);s=s[:,-1:].expand(-1,5,-1)
        b,n=s.shape[:2];goal=self.language(self.words[t])[:,None,:]
        q=self.sensor(((s-self.mean)/self.std).clamp(-6,6))+goal
        cells=self.vision(v.float())+self.regions[None,None]
        flat=cells.reshape(b*n,8,WIDTH)
        h=q+self.spatial(q.reshape(-1,1,WIDTH),flat,flat,need_weights=False)[0].reshape(b,n,WIDTH)
        windows=torch.stack([h[:,i:i+3] for i in range(3)],1).reshape(-1,3,WIDTH)
        keys=self.norm(windows)
        last=windows[:,-1]+self.temporal(keys[:,-1:],keys,keys,need_weights=False)[0][:,0]
        z=last.reshape(b,3,WIDTH)
        if self.mode=="turn":
            tangent=F.normalize(z[:,1:]-z[:,:-1],dim=-1,eps=1e-5)
            signal=(tangent[:,1]-tangent[:,0])*WIDTH**.5
        else:signal=z[:,-1]
        scale,bias=self.condition(torch.cat((z[:,-1],signal),dim=-1)).chunk(2,-1)
        return 1+.5*scale.tanh(),bias.tanh()

    def forward(self,v,s,t,hidden):
        scale,bias=self.context(v,s,t)
        return ((hidden.float()@self.left)*scale[:,None,None]+bias[:,None,None])@self.right
