"""A fully trainable, dual-view conditional flow expert and its three matched clocks."""
import hashlib
import math
import re

import torch
from torch import nn
from torch.nn import functional as F

D = 96
H = 20
L = 5
MIN_AGE = 3


def words(instruction):
    tokens = re.findall(r"[a-z0-9]+", instruction.lower().replace("_", " "))
    return [1+int.from_bytes(hashlib.sha256(w.encode()).digest()[:2],"little")%1023 for w in tokens][:32]


class Attention(nn.Module):
    def __init__(self, causal=False):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.qkv = nn.Linear(D,3*D)
        self.out = nn.Linear(D,D)
        self.ff = nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
        self.causal = causal

    def forward(self,x):
        b,t,_=x.shape
        q,k,v=(a.reshape(b,t,4,D//4).transpose(1,2) for a in self.qkv(self.norm(x)).chunk(3,dim=-1))
        h=F.scaled_dot_product_attention(q,k,v,is_causal=self.causal)
        x=x+self.out(h.transpose(1,2).reshape(b,t,D))
        return x+self.ff(x)


class Expert(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in {"fixed","direct","turn"}
        self.mode=mode
        cnn=[]
        channels=3
        for width in (24,32,48,D):
            cnn.extend([nn.Conv2d(channels,width,3,2,1),nn.GroupNorm(8,width),nn.SiLU()])
            channels=width
        self.camera=nn.Sequential(*cnn)
        self.spatial_position=nn.Parameter(torch.randn(2,16,D)*.03)
        self.language=nn.Embedding(1024,D,padding_idx=0)
        self.sensor=nn.Sequential(nn.Linear(D+15,D),nn.LayerNorm(D),nn.SiLU(),nn.Linear(D,D))
        self.view_query=nn.Linear(D,D)
        self.view_value=nn.Linear(2*D,D)
        self.temporal=nn.Sequential(Attention(True),Attention(True),nn.LayerNorm(D))
        self.command=nn.Linear(7,D)
        self.action_position=nn.Parameter(torch.randn(H,D)*.04)
        self.flow_time=nn.Sequential(nn.Linear(16,D),nn.SiLU(),nn.Linear(D,D))
        self.action_expert=nn.Sequential(Attention(),Attention(),nn.LayerNorm(D),nn.Linear(D,7))
        self.queue=nn.Sequential(nn.Linear(8*H+1,D),nn.SiLU(),nn.Linear(D,D))
        self.path=nn.Sequential(nn.Linear(2*D,D),nn.SiLU(),nn.Linear(D,D))
        self.orientation=nn.Linear(D,D)
        self.age_bias=nn.Parameter(torch.tensor(.08))
        self.clock_bias=nn.Parameter(torch.tensor(-.2))
        self.register_buffer("q_mean",torch.zeros(8))
        self.register_buffer("q_sd",torch.ones(8))
        self.register_buffer("a_mean",torch.zeros(7))
        self.register_buffer("a_sd",torch.ones(7))
        self.register_buffer("threshold",torch.tensor(0.))

    def vision(self,pixels):
        shape=pixels.shape[:-3]
        rgb=pixels.reshape(-1,64,64,3).permute(0,3,1,2).float()/127.5-1.
        tokens=self.camera(rgb).flatten(2).transpose(1,2)
        return tokens.reshape(*shape,16,D)

    def history(self,vision,q,previous,text):
        emb=self.language(text).sum(1)/(text!=0).sum(1,keepdim=True).clamp_min(1)
        emb=emb[:,None].expand(-1,q.shape[1],-1)
        sensor=self.sensor(torch.cat((emb,((q-self.q_mean)/self.q_sd).clamp(-8,8),
                                      ((previous-self.a_mean)/self.a_sd).clamp(-8,8)),-1))
        visual=vision+self.spatial_position
        weights=((self.view_query(sensor)[:,:,None,None]*visual).sum(-1)/math.sqrt(D)).softmax(-1)
        pooled=(weights[...,None]*visual).sum(-2).flatten(-2)
        return self.temporal(sensor+self.view_value(pooled))

    def velocity(self,noisy,t,h):
        phase=t[:,None]*torch.exp(torch.linspace(0,math.log(128),8,device=t.device))[None]
        stamp=self.flow_time(torch.cat((phase.sin(),phase.cos()),-1))
        return self.action_expert(self.command(noisy)+self.action_position+h[:,None]+stamp[:,None])

    def forecast(self,h,noise,steps):
        x=noise
        for j in range(steps):
            t=h.new_full((len(h),),j/steps)
            x=x+self.velocity(x,t,h)/steps
        return x

    def physical(self,normalized):
        raw=normalized*self.a_sd+self.a_mean
        return torch.cat((raw[...,:6].clamp(-1,1),torch.where(raw[...,6:]>=0,1.,-1.)),-1)

    def score(self,h,plan,age,launch=None):
        # A plan token sees only the ordered commands that still remain at its decision time.
        age3=(age[:,None]-torch.tensor([4,2,0],device=age.device)).clamp_min(0)
        mask=torch.arange(H,device=age.device)[None,None]>=age3[...,None]
        commands=(plan-self.a_mean)/self.a_sd
        held=torch.cat((commands[:,None]*mask[...,None],mask[...,None].to(plan.dtype)),dim=-1)
        queue=self.queue(torch.cat((held.flatten(-2),age3[...,None]/H),-1))
        context=h[:,-3:]
        path=context+self.path(torch.cat((context,queue),-1))
        direction=F.normalize(self.orientation(queue[:,-1]+context[:,-1]),dim=-1)
        if self.mode=="turn":
            tangents=F.normalize(path[:,1:]-path[:,:-1],dim=-1,eps=1e-6)
            evidence=tangents[:,1]-tangents[:,0]
        else:
            evidence=F.normalize(path[:,-1],dim=-1,eps=1e-6)
        return 5*(evidence*direction).sum(-1)+self.clock_bias+self.age_bias*(age-10)

