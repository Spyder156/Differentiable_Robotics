"""Task and queue conditioned geometry using every released spatial feature channel."""
import math
import torch
from torch import nn
from torch.nn import functional as F

WIDTH=96


class Observer(nn.Module):
    def __init__(self,size,text_size,mode):
        super().__init__()
        self.mode=mode
        self.visual=nn.ModuleList(nn.Sequential(nn.LayerNorm(size),nn.Linear(size,64)) for _ in range(2))
        self.pos=nn.Parameter(torch.randn(2,16,64)*.025)
        self.instruction=nn.Sequential(nn.LayerNorm(text_size),nn.Linear(text_size,64))
        self.sensor=nn.Sequential(nn.Linear(64+15,WIDTH),nn.LayerNorm(WIDTH),nn.SiLU())
        self.query=nn.Linear(WIDTH,128)
        self.fuse=nn.Sequential(nn.Linear(WIDTH+128,WIDTH),nn.LayerNorm(WIDTH),nn.SiLU())
        self.qkv=nn.Linear(WIDTH,3*WIDTH)
        self.temporal=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,2*WIDTH),nn.GELU(),nn.Linear(2*WIDTH,WIDTH))
        self.held=nn.Sequential(nn.Linear(81,WIDTH),nn.LayerNorm(WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))
        self.path=nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))
        self.orientation=nn.Linear(2*WIDTH,WIDTH)
        self.change=nn.Sequential(nn.Linear(WIDTH,WIDTH),nn.SiLU(),nn.Linear(WIDTH,4*7))
        self.replacement=nn.Sequential(nn.Linear(WIDTH,WIDTH),nn.SiLU(),nn.Linear(WIDTH,10*7))
        self.register_buffer("qmean",torch.zeros(8));self.register_buffer("qsd",torch.ones(8))

    def forward(self,v,text,q,previous,plan,age):
        v=v.float();text=text.float()
        info=self.sensor(torch.cat((self.instruction(text),((q-self.qmean)/self.qsd).clamp(-8,8),previous),-1))
        query=self.query(info).reshape(len(v),v.shape[1],2,64)
        views=[]
        for i,encoder in enumerate(self.visual):
            cells=encoder(v[:,:,i])+self.pos[i]
            logits=(cells*query[:,:,i,None]).sum(-1)/8
            views.append((logits.softmax(-1)[...,None]*cells).sum(-2))
        x=self.fuse(torch.cat((info,*views),-1))
        qry,key,value=self.qkv(x).chunk(3,-1)
        mask=torch.ones(x.shape[1],x.shape[1],device=x.device,dtype=torch.bool).triu(1)
        weights=(qry@key.transpose(1,2)/math.sqrt(WIDTH)).masked_fill(mask,-1e4).softmax(-1)
        h=x+weights@value
        h=(h+self.temporal(h))[:,-3:]
        age3=(age[:,None]-torch.tensor([4,2,0],device=x.device)[None,:]).clamp_min(0)
        keep=torch.arange(10,device=x.device)[None,None,:]>=age3[...,None]
        commands=torch.cat((plan[:,None]*keep[...,None],keep[...,None].float()),-1)
        queue=self.held(torch.cat((commands.flatten(-2),age3[...,None]/10),-1))
        z=h+self.path(torch.cat((h,queue),-1))
        direction=F.normalize(self.orientation(torch.cat((queue[:,-1],h[:,-1]),-1)),dim=-1)
        if self.mode=="turn":
            t=F.normalize(z[:,1:]-z[:,:-1],dim=-1,eps=1e-6)
            evidence=t[:,1]-t[:,0]
        else:
            evidence=F.normalize(z[:,-1],dim=-1)
        logit=5*(evidence*direction).sum(-1)+.35*(age.float()-8)
        return logit,self.change(evidence).reshape(-1,4,7),self.replacement(z[:,-1]).reshape(-1,10,7),evidence

