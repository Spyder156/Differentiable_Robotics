"""Instruction-conditioned ACT on frozen scene and spatial INERTIA cells."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    kind: str
    width: int = 192
    history: int = 12
    horizon: int = 20
    cells: int = 128
    scene: int = 256
    slots: int = 16
    layers: int = 3
    aux: str = "none"


def stack(width, layers, heads=6):
    block = nn.TransformerEncoderLayer(width, heads, width*4, dropout=0, batch_first=True)
    return nn.TransformerEncoder(block, layers, enable_nested_tensor=False)


class TimedVision(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg=cfg
        self.text=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,192))
        self.spatial=nn.Sequential(nn.LayerNorm(cfg.cells),nn.Linear(cfg.cells,64))
        self.locations=nn.Parameter(torch.randn(cfg.slots,64)*.025)
        self.queries=nn.Linear(192,256)
        self.flat=nn.Sequential(nn.LayerNorm(cfg.scene+cfg.cells*cfg.slots),nn.Linear(cfg.scene+cfg.cells*cfg.slots,192))
        self.time=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,32))
        self.merge=nn.Sequential(nn.Linear(192+256+15+32,256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,cfg.width))
        self.goal=nn.Linear(192,cfg.width)
        self.register_buffer("periods",torch.tensor([4.,12.,36.,108.]))
        if cfg.kind in ("memory","binding","correspond"):
            self.memory_query=nn.Linear(192+15,128)
            self.memory_keys=nn.Linear(64,64)
            self.memory_values=nn.Linear(64,64)
            self.memory_out=nn.Linear(128,cfg.width)
            self.age_bias=nn.Parameter(torch.tensor([.09,.01]))
        if cfg.kind in ("binding","correspond"):
            self.patch_motion=nn.Sequential(nn.Linear(64*2+3,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,64))
            axis=torch.linspace(-1.,1.,4)
            self.register_buffer("xy",torch.stack(torch.meshgrid(axis,axis,indexing="ij"),-1).reshape(-1,2))
            self.motion_temp=nn.Parameter(torch.tensor(2.))
        self.causal=cfg.kind in ("causal","gru","binding")

    def forward(self,z,q,prev,tick,language):
        B,H=z.shape[:2];cfg=self.cfg
        dt=torch.diff(tick,dim=1,prepend=tick[:,:1]).clamp_min(0)
        delta=tick-tick[:,:1]
        phase=tick[...,None]*2*math.pi/self.periods
        times=torch.cat([phase.sin(),phase.cos(),(tick/300)[...,None],(delta/12)[...,None],
                         (dt/4)[...,None],torch.log1p(tick.clamp_min(0))[...,None]/6],-1)
        goal=self.text(language)
        cells=z[:,:,cfg.scene:].reshape(B,H,cfg.slots,cfg.cells)
        clean=self.spatial(cells)
        grid=clean+self.locations
        if cfg.kind in ("binding","correspond"):
            old=torch.cat([clean[:,:1],clean[:,:-1]],1)
            sim=F.normalize(clean.float(),dim=-1)@F.normalize(old.float(),dim=-1).transpose(-1,-2)
            penalty=torch.cdist(self.xy,self.xy).square()[None,None]
            affinity=(sim*self.motion_temp.exp().clamp_max(50)-penalty).softmax(-1)
            matched=(affinity.to(old.dtype)@old)
            movement=self.xy-affinity@self.xy
            entropy=-(affinity.clamp_min(1e-7).log()*affinity).sum(-1,keepdim=True)/math.log(cfg.slots)
            grid=grid+self.patch_motion(torch.cat([clean,clean-matched,movement,entropy],-1))*(dt>0)[...,None,None]
        query=self.queries(goal).reshape(B,4,64)
        weights=torch.einsum("bhsc,bkc->bhks",grid,query).mul(.125).softmax(-1)
        read=(weights@grid).flatten(-2)
        sensor=torch.cat([q,prev],-1)
        x=self.merge(torch.cat([self.flat(z),read,sensor,self.time(times)],-1))+self.goal(goal)[:,None]
        if cfg.kind in ("memory","binding","correspond"):
            asks=self.memory_query(torch.cat([goal[:,None].expand(-1,H,-1),sensor],-1)).reshape(B,H,2,64)
            keys=self.memory_keys(grid).reshape(B,H*cfg.slots,64)
            values=self.memory_values(grid).reshape(B,H*cfg.slots,64)
            score=torch.einsum("bhkc,bsc->bhks",asks,keys)*.125
            age=(tick[:,:,None]-tick[:,None,:]).abs().repeat_interleave(cfg.slots,-1)
            score=score-age[:,:,None]*F.softplus(self.age_bias)[None,None,:,None]
            if self.causal:
                future=torch.arange(H,device=z.device)[None,:]>torch.arange(H,device=z.device)[:,None]
                score=score.masked_fill(future.repeat_interleave(cfg.slots,dim=1)[None,:,None],-torch.inf)
            x=x+self.memory_out(torch.einsum("bhks,bsc->bhkc",score.softmax(-1),values).flatten(-2))
        return x


class AttentionActor(nn.Module):
    """mix consumes only observations through the decision tick, returning the full path."""
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;w=cfg.width
        for name,n in (("vm",cfg.scene+cfg.slots*cfg.cells),("vs",cfg.scene+cfg.slots*cfg.cells),("qm",8),("qs",8),("am",7),("astd",7)):
            self.register_buffer(name,torch.ones(n)if name in ("vs","qs","astd")else torch.zeros(n))
        self.visual=TimedVision(cfg)
        self.pos=nn.Parameter(torch.randn(cfg.history,w)*.035)
        if cfg.kind=="gru":
            reference=cfg.layers*(12*w*w+13*w)
            def count(h):
                return 3*h*w+3*h*h+6*h+(cfg.layers-1)*(6*h*h+6*h)+h*w+w
            h=min(range(64,512,4),key=lambda h:abs(count(h)-reference))
            self.context=nn.GRU(w,h,cfg.layers,batch_first=True)
            self.output=nn.Linear(h,w)
        else:
            self.context=stack(w,cfg.layers)
        self.register_buffer("mask",torch.triu(torch.ones(cfg.history,cfg.history,dtype=torch.bool),diagonal=1))
        self.label=nn.Linear(7,w);self.postpos=nn.Parameter(torch.randn(cfg.horizon+1,w)*.035)
        self.posterior=stack(w,2);self.gaussian=nn.Linear(w,64);self.latent=nn.Linear(32,w)
        self.query=nn.Parameter(torch.randn(cfg.horizon,w)*.035)
        layer=nn.TransformerDecoderLayer(w,6,w*4,dropout=0,batch_first=True)
        self.decoder=nn.TransformerDecoder(layer,4);self.action=nn.Linear(w,7);self.pose=nn.Linear(w,8)
        if cfg.aux!="none":
            self.forecast=nn.Sequential(nn.Linear(w+7*12+3,w),nn.LayerNorm(w),nn.GELU(),nn.Linear(w,cfg.scene+cfg.slots*cfg.cells))

    def mix(self,z,q,prev,tick,language):
        """z is unstandardized native INERTIA. q and previous command are native units."""
        x=self.visual((z-self.vm)/self.vs,(q-self.qm)/self.qs,prev,tick.float(),language)
        h=x.size(1);x=x+self.pos[:h]
        if self.cfg.kind=="gru":return self.output(self.context(x)[0])
        return self.context(x,mask=self.mask[:h,:h] if self.visual.causal else None)

    def plan(self,memory,target=None,valid=None):
        b=len(memory);latent=memory.new_zeros(b,32);kl=latent.sum()
        if target is not None:
            seq=torch.cat([memory[:,-1:],self.label(target)],1)+self.postpos
            pad=torch.cat([torch.zeros_like(valid[:,:1]),~valid],1)
            mean,lv=self.gaussian(self.posterior(seq,src_key_padding_mask=pad)[:,0]).chunk(2,-1)
            lv=lv.clamp(-10,6);latent=mean+torch.randn_like(mean)*(.5*lv).exp()
            kl=(-.5*(1+lv-mean.square()-lv.exp())).sum(-1).mean()
        decoded=self.decoder(self.query.expand(b,-1,-1),torch.cat([memory,self.latent(latent)[:,None]],1))
        return self.action(decoded),self.pose(decoded),kl

    def native(self,pred):
        a=pred*self.astd+self.am
        return torch.cat([a[...,:6].clamp(-1,1),torch.where(a[...,6:]>0,1.,-1.)],-1)

    def predict_change(self,memory,actions):
        results=[]
        for index,h in enumerate((4,8,12)):
            cmd=actions[:,:12].clone();cmd[:,h:]=0
            if self.cfg.aux=="state":cmd.zero_()
            level=F.one_hot(torch.full((len(cmd),),index,device=cmd.device),num_classes=3)
            results.append(self.forecast(torch.cat([memory[:,-1],cmd.flatten(1),level],-1)))
        return torch.stack(results,1)
