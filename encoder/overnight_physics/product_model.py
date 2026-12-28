"""An exactly retained appearance state and a separate causal action-conditioned innovation."""
import torch
from torch import nn
from motion import ControlPath,mlp,time_features,Motion

class Product(nn.Module):
    def __init__(self,method):
        super().__init__();self.method=method
        if method in ("static","literal"):return
        self.controls=ControlPath()
        self.predict=mlp(32*3+36,96,32)
        self.input=nn.Linear(32,32);self.observer=Motion("attention_physical")
        self.read=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,32))
    @staticmethod
    def previous(x):
        return torch.cat([x[:,:1],x[:,:-1]],1)
    def anticipate(self,x,u,mask,sec):
        prev=self.previous(x);prev2=self.previous(prev)
        dt=sec-self.previous(sec);prior_span=self.previous(dt)
        rate=(prev-prev2)/(prior_span[:,:,None,None]*20).clamp_min(1)
        path=torch.cat([self.controls(u,mask,dt),time_features(dt)],-1)
        context=prev[:,:,0:1].expand_as(prev)
        obs=torch.cat([prev,context,rate,path[:,:,None].expand(-1,-1,17,-1)],-1)
        return self.predict(obs)*(dt*20).clamp(0,8)[:,:,None,None]
    def encode(self,x,u,mask,sec):
        actual=x-self.previous(x)
        if self.method=="static":dy=torch.zeros_like(x);expected=dy
        elif self.method=="literal":dy=actual;expected=torch.zeros_like(x)
        else:
            expected=self.anticipate(x,u,mask,sec)
            innovation=actual-expected if self.method=="innovation" else actual
            inp=x+self.input(innovation)
            state=self.observer(inp,u,mask,sec)-inp
            dy=self.read(state)+innovation
        return torch.cat([x,dy],-1),expected
    def forward(self,x,u,mask,sec):return self.encode(x,u,mask,sec)[0]


class Readout(nn.Module):
    def __init__(self):
        super().__init__();self.cell=mlp(64,64,48);self.focus=nn.Linear(48,1);self.motor=mlp(96,96,10);self.inv=mlp(192,128,11)
    def pool(self,z):
        h=self.cell(z);return torch.cat([h[...,0,:],(self.focus(h[...,1:,:]).softmax(dim=-2)*h[...,1:,:]).sum(-2)],-1)
    def action(self,z):return self.motor(self.pool(z))
    def inverse(self,start,end):
        a=self.pool(start);b=self.pool(end);return self.inv(torch.cat([a,b-a],-1))
