"""One-pass multi-modal feature attention and a two-stage spatial/GRU control."""
import torch
from torch import nn
from torch.nn import functional as F


class UnifiedPolicy(nn.Module):
    def __init__(self,architecture,clock,future=False):
        super().__init__();self.arch=architecture;self.clock=clock;self.future=future
        self.image=nn.Linear(128,96);self.global_token=nn.Linear(32,96);self.robot=nn.Linear(8,96);self.lang=nn.Linear(512,96)
        self.spatial_pos=nn.Parameter(torch.randn(5,96)*.02);self.relative=nn.Parameter(torch.zeros(4,19))
        self.q=nn.Linear(96,96);self.k=nn.Linear(96,96);self.v=nn.Linear(96,96);self.out=nn.Linear(96,96)
        self.norm=nn.LayerNorm(96)
        if architecture=='two_stage':self.memory=nn.GRU(96,96,batch_first=True)
        # Reinvest the second stage's GRU parameters in the single attention block.
        ff=96 if architecture=='two_stage' else 385
        self.ff=nn.Sequential(nn.Linear(96,ff),nn.GELU(),nn.Linear(ff,96))
        self.surface=nn.Linear(96,128);self.plan=nn.Sequential(nn.Linear(224,96),nn.GELU(),nn.Linear(96,128))
        self.motor=nn.Sequential(nn.Linear(96+256+1,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,7))

    def forward(self,x,q,txt):
        b,t=x.shape[:2];measured=self.robot(q);language=self.lang(txt)[:,None];gl=self.global_token(x[:,:,0])
        # Pack each 2x2 neighborhood retaining all four features in known positions.
        regions=x[:,:,1:].reshape(b,t,2,2,2,2,32).permute(0,1,2,4,3,5,6).reshape(b,t,4,128)
        queries=measured+language+gl
        tokens=torch.cat([queries[:,:,None],self.image(regions)+language[:,:,None]],2)+self.spatial_pos
        shape=lambda v:v.reshape(b,-1,4,24).transpose(1,2)
        axis=torch.arange(t,device=x.device);lag=axis[:,None]-axis.repeat_interleave(5)[None]
        valid=(lag==0) if self.arch=='two_stage' else ((lag>=-4)&(lag<=5) if self.future else (lag>=0)&(lag<=9))
        bias=self.relative[:,(lag+9).clamp(0,18)].masked_fill(~valid[None],-float('inf'))[None].to(x.dtype)
        attn=F.scaled_dot_product_attention(shape(self.q(queries)),shape(self.k(tokens)),shape(self.v(tokens)),attn_mask=bias)
        h=self.norm(queries+self.out(attn.transpose(1,2).reshape(b,t,96)));h=self.norm(h+self.ff(h))
        if self.arch=='two_stage':h=self.memory(h)[0]
        s=self.surface(h)
        if self.clock=='dense':
            point=self.plan(torch.cat([h,s],-1));age=x.new_zeros(b,t,1)
            y=self.motor(torch.cat([h,s,point,age],-1));return y,None,None,h
        # Only complete ten-control blocks are scored online and offline.
        dest=self.plan(torch.cat([h[:,::10],s[:,::10]],-1))
        age=(axis%10/9)[None,:,None].expand(b,-1,-1)
        y=self.motor(torch.cat([h,s,dest.repeat_interleave(10,1)[:,:t]-s,age],-1))
        return y,dest,s[:,9::10],h

