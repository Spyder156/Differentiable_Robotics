"""Intermittent semantic measurements and causal visual innovations at the control rate."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cached_teacher import CachedState,qkv,update
from student import resize

STRIDE=8


class Innovation(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        layers=[]
        for c,d in [(9,24),(24,32),(32,48),(48,64)]:
            layers.extend((nn.Conv2d(c,d,3,stride=2,padding=1,bias=False),nn.GroupNorm(8,d),nn.SiLU()))
        self.pixels=nn.Sequential(*layers,nn.Flatten(),nn.Linear(1024,160),nn.LayerNorm(160))
        self.measured=nn.Linear(256,96);self.trend=nn.Linear(256,96)
        self.fuse=nn.Sequential(nn.Linear(160+96+96+4,320),nn.LayerNorm(320),nn.SiLU(),nn.Linear(320,320),nn.SiLU())
        self.residual=nn.Linear(320,256);self.gate=nn.Linear(320,256);self.inverse=nn.Linear(320,7)
        nn.init.zeros_(self.residual.weight);nn.init.zeros_(self.residual.bias)
        nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,-1.)
        self.register_buffer('mu',torch.zeros(256));self.register_buffer('std',torch.ones(256));self.register_buffer('variation',torch.ones(256))

    def forward(self,current,measured,previous,u,prior,age):
        shape=current.shape[:-3]
        cur=current.reshape(-1,64,64,3).permute(0,3,1,2).float()/255
        key=measured.reshape_as(current).reshape(-1,64,64,3).permute(0,3,1,2).float()/255
        past=previous.reshape_as(current).reshape(-1,64,64,3).permute(0,3,1,2).float()/255
        if self.mode=='no_current_pixels':cur=key;past=key
        patch=self.pixels(torch.cat((key*2-1,(cur-key)*5,(cur-past)*10),dim=1)).reshape(*shape,-1)
        # Age is known at the instant the camera is received. The two anchors are the last real DINO measurements.
        v=(u-prior)/self.variation
        phase=age.float()/STRIDE
        clock=torch.stack((phase,phase.square(),(phase*torch.pi).sin(),(phase*torch.pi).cos()),dim=-1)
        h=self.fuse(torch.cat((patch,self.measured((u-self.mu)/self.std),self.trend(v),clock),dim=-1))
        delta=phase[...,None]*(v*self.gate(h).sigmoid()+self.residual(h))
        return u+self.variation*delta,self.inverse(h)


class ProjectedState(CachedState):
    """Exact language surface after the affine projection; update on every actual control."""
    @torch.inference_mode()
    def projected(self,measurement):
        a=self.parent.assets;s=a.surface
        self.ema=measurement if self.ema is None else a.alpha*measurement+(1-a.alpha)*self.ema
        angle=(2*torch.pi*self.t)/self.parent.periods
        x=(s.inp[1](self.ema)+s.pos(torch.cat((angle.sin(),angle.cos()))))[None,None]
        if self.used==self.capacity:self.grow(2*self.capacity)
        for i,layer in enumerate(self.parent.layers):
            q,k,v=qkv(layer,x);kk,vv=self.cache[i];j=self.prefix[i][0].shape[2]+self.used
            kk[:,:,j:j+1].copy_(k);vv[:,:,j:j+1].copy_(v)
            x=update(layer,x,q,kk[:,:,:j+1],vv[:,:,:j+1])
        self.used+=1;self.t+=1
        return s.out(x)[0,0]


class InnovationStream:
    def __init__(self,parent,task,mode,model=None):
        self.parent=parent;self.mode=mode;self.model=model
        self.state=ProjectedState(parent,task);self.t=0;self.last=None;self.prior=None;self.last_pixels=None;self.previous_pixels=None

    @torch.inference_mode()
    def observe(self,image):
        a=self.parent.assets;age=self.t%STRIDE;small=None
        if self.model is not None:
            small=torch.as_tensor(np.array(resize(image),copy=True),device=a.device)[None]
        if age==0:
            raw=a.vision_batch([image])[0];v=a.surface.inp[0]((raw-a.xmean)/a.xstd)
            self.prior=v if self.last is None else self.last
            self.last=v;self.last_pixels=small
        elif self.mode=='hold':v=self.last
        elif self.mode=='velocity':v=self.last+(age/STRIDE)*(self.last-self.prior)
        else:
            v,_=self.model(small,self.last_pixels,self.previous_pixels,self.last[None],self.prior[None],torch.tensor([age],device=a.device));v=v[0]
        self.previous_pixels=small;self.t+=1
        return self.state.projected(v)

