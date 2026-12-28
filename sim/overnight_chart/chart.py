"""A smooth, invertible change of camera coordinates that preserves the spatial grid."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class MonotoneBlock(nn.Module):
    def __init__(self, width, limit, seed):
        super().__init__()
        self.limit = limit
        g=torch.Generator().manual_seed(seed)
        for j in range(2):
            perm=torch.randperm(width,generator=g)
            self.register_buffer(f"perm{j}",perm)
            self.register_buffer(f"inv{j}",perm.argsort())
        self.angle=nn.Parameter(torch.rand(2,width//2,generator=g)*math.pi)
        self.low=nn.Parameter(torch.zeros(width))
        self.high=nn.Parameter(torch.zeros(width))
        self.offset=nn.Parameter(torch.zeros(width))

    def rotate(self,x,j,inverse=False):
        if not inverse:x=x[...,getattr(self,f"perm{j}")]
        first,last=x.chunk(2,dim=-1)
        angle=-self.angle[j] if inverse else self.angle[j]
        c,s=angle.cos(),angle.sin()
        y=torch.cat((first*c-last*s,first*s+last*c),dim=-1)
        return y[...,getattr(self,f"inv{j}")] if inverse else y

    def forward(self,x):
        u=self.rotate(self.rotate(x,0),1)
        low=(self.limit*torch.tanh(self.low/self.limit)).exp()
        high=(self.limit*torch.tanh(self.high/self.limit)).exp()
        # Derivative is a convex combination of low and high at every input.
        # Compute the residual directly so zero parameters give a bit-exact identity.
        change=(low-1)*u+(high-low)*(F.softplus(u-self.offset)-F.softplus(-self.offset))
        return x+self.rotate(self.rotate(change,1,True),0,True)


class Chart(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        factor={"bounded":2.,"wide":64.}[mode]
        lim=math.log(factor)/3
        self.cls=nn.Sequential(*[MonotoneBlock(256,lim,19+j) for j in range(3)])
        self.cells=nn.Sequential(*[MonotoneBlock(128,lim,71+j) for j in range(3)])
        self.register_buffer("center",torch.zeros(2304))
        self.register_buffer("scale",torch.ones(1))

    def forward(self,z):
        x=(z-self.center)/self.scale
        a,b=x[:,:256],x[:,256:].reshape(-1,16,128)
        dx=torch.cat((self.cls(a)-a,(self.cells(b)-b).flatten(1)),dim=1)
        return z+dx*self.scale

    @classmethod
    def load(cls,path,device):
        d=torch.load(path,weights_only=True,map_location="cpu")
        net=cls(d["mode"]);net.load_state_dict(d["state"])
        return net.to(device).eval()
