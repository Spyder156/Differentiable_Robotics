"""An instruction-conditioned spatial/history ACT with a single arm-and-gripper decoder."""
import torch
from torch import nn
from torch.nn import functional as F

K=20
H=6
W=192


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('qm',torch.zeros(8));self.register_buffer('qs',torch.ones(8))
        self.register_buffer('am',torch.zeros(7));self.register_buffer('astd',torch.ones(7))
        self.text=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,W))
        self.patch=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64))
        self.place=nn.Parameter(torch.randn(17,64)*.03)
        self.probe=nn.Linear(W,4*64)
        self.vision=nn.Sequential(nn.LayerNorm(17*32),nn.Linear(17*32,W))
        self.sensor=nn.Sequential(nn.Linear(W+256+15,W),nn.LayerNorm(W),nn.GELU(),nn.Linear(W,W))
        self.pos=nn.Parameter(torch.randn(H,W)*.04)
        self.ctx=nn.TransformerEncoder(nn.TransformerEncoderLayer(W,6,768,0.,batch_first=True),4)
        self.label=nn.Linear(7,W);self.postpos=nn.Parameter(torch.randn(K+1,W)*.04)
        self.post=nn.TransformerEncoder(nn.TransformerEncoderLayer(W,6,640,0.,batch_first=True),2)
        self.gaussian=nn.Linear(W,64);self.latent=nn.Linear(32,W)
        self.query=nn.Parameter(torch.randn(K,W)*.04)
        self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(W,6,768,0.,batch_first=True),4)
        self.arm=nn.Linear(W,7);self.pose=nn.Linear(W,8)

    def observe(self,v,q,p,lang):
        goal=self.text(lang);cells=self.patch(v)+self.place
        query=self.probe(goal).reshape(-1,4,64)
        weights=torch.einsum('bhpc,bjc->bhjp',cells,query).mul(.125).softmax(-1)
        attended=(weights@cells).flatten(-2)
        x=torch.cat([self.vision(v.flatten(-2)),attended,(q-self.qm)/self.qs,p],-1)
        return self.sensor(x)+goal[:,None]

    def plan(self,history,targets=None,valid=None):
        encoded=self.ctx(history+self.pos);latent=history.new_zeros(len(history),32);kl=latent.sum()
        if targets is not None:
            obs=torch.cat([encoded[:,-1:],self.label(targets)],1)+self.postpos
            mean,logvar=self.gaussian(self.post(obs,src_key_padding_mask=torch.cat([torch.zeros_like(valid[:,:1]),~valid],1))[:,0]).chunk(2,-1)
            logvar=logvar.clamp(-10,6);latent=mean+torch.randn_like(mean)*torch.exp(.5*logvar)
            kl=(-.5*(1+logvar-mean.square()-logvar.exp())).sum(-1).mean()
        pred=self.dec(self.query.expand(len(history),-1,-1),torch.cat([encoded,self.latent(latent)[:,None]],1))
        return self.arm(pred),self.pose(pred),kl

    def native(self,pred):
        raw=pred*self.astd+self.am
        return torch.cat([raw[...,:6].clamp(-1,1),torch.where(raw[...,6:]>0,1.,-1.)],-1)
