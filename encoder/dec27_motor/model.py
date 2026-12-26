"""Shared feature-conditioned ACT, destination-only and hybrid action generators."""
import torch
from torch import nn
from torch.nn import functional as F

K=16
W=96


class ChunkMotor(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.context=nn.Linear(271,W)
        self.pos=nn.Parameter(torch.randn(6,W)*.02)
        self.action=nn.Linear(7,W)
        self.post_pos=nn.Parameter(torch.randn(K+1,W)*.02)
        self.posterior=nn.TransformerEncoder(nn.TransformerEncoderLayer(W,4,256,0.,batch_first=True),2)
        self.gaussian=nn.Linear(W,32)
        self.latent=nn.Linear(16,W)
        self.horizon=nn.Embedding(16,W)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(W,4,256,0.,batch_first=True),2)
        self.destination=nn.Linear(W,256)
        self.dest_embed=nn.Linear(256,W)
        self.queries=nn.Parameter(torch.randn(K,W)*.02)
        self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(W,4,256,0.,batch_first=True),2)
        self.output=nn.Linear(W,7)
        self.feedback=nn.Sequential(nn.Linear(256+256+15+W,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,7))
        for key,width in [('q',8),('a',7)]:
            self.register_buffer(key+'m',torch.zeros(width));self.register_buffer(key+'s',torch.ones(width))

    def predict(self,z,q,p,h,actions=None,valid=None,zero=False):
        ctx=self.context(torch.cat([z,(q-self.qm)/self.qs,p],-1))+self.pos
        latent=z.new_zeros(len(z),16);kl=z.new_zeros(())
        if actions is not None:
            post=torch.cat([ctx[:,-1:],self.action(actions)],1)+self.post_pos
            mask=torch.cat([torch.zeros_like(valid[:,:1]),~valid],1)
            mu,lv=self.gaussian(self.posterior(post,src_key_padding_mask=mask)[:,0]).chunk(2,-1)
            lv=lv.clamp(-10,6);latent=mu+torch.randn_like(mu)*torch.exp(lv/2)
            kl=(-.5*(1+lv-mu.square()-lv.exp())).sum(-1).mean()
        memory=self.encoder(torch.cat([self.latent(latent)[:,None],ctx],1)+self.horizon(h)[:,None])
        move=self.destination(memory[:,-1])
        if zero:move=torch.zeros_like(move)
        if self.kind=='hybrid':memory=torch.cat([memory,self.dest_embed(move)[:,None]],1)
        seq=None if self.kind=='destination' else self.output(self.decoder(self.queries.expand(len(z),-1,-1),memory))
        return seq,move,kl

    def feedback_action(self,move,z0,z,q,p,age):
        return self.feedback(torch.cat([move[:,None].expand(-1,z.shape[1],-1),z-z0[:,None],(q-self.qm)/self.qs,p,self.queries[age]],-1))

    def native(self,a):
        raw=a*self.get_buffer('as')+self.am
        return torch.cat([raw[...,:6].clamp(-1,1),torch.where(raw[...,6:]>0,1.,-1.)],-1)
