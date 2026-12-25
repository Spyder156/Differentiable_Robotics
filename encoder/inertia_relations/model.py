"""Stateless, trainable DINO-token projector with a retained spatial layout."""
import torch
from torch import nn


class FrameEncoder(nn.Module):
    def __init__(self,projection):
        super().__init__()
        for key,value in projection.items():self.register_buffer(key,value.clone())
        self.raw=nn.Linear(768,128);self.spatial_pos=nn.Parameter(torch.randn(17,128)*.015)
        self.context=nn.TransformerEncoderLayer(128,4,256,dropout=0.,batch_first=True,norm_first=True,activation='gelu')
        self.cls_delta=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256));self.patch_delta=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128))
        self.cls_gain=nn.Parameter(torch.zeros(256));self.patch_gain=nn.Parameter(torch.zeros(128))
        for head in (self.cls_delta,self.patch_delta):nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)

    def base_tokens(self,t):
        cls=(t[:,0]-self.cls_mean)@self.cls_basis/self.cls_scale
        patch=(t[:,1:]-self.patch_mean)@self.patch_basis/self.patch_scale
        return cls,patch

    def anchor(self,x):
        c,p=self.base_tokens(x.reshape(-1,17,768).float());return torch.cat((c,p.flatten(1)),1).reshape(*x.shape[:-1],2304)

    def forward(self,x):
        t=x.reshape(-1,17,768).float();c,p=self.base_tokens(t)
        h=self.context(self.raw(t)+self.spatial_pos[None]);c=c*(1+self.cls_gain.tanh())+self.cls_delta(h[:,0]);p=p*(1+self.patch_gain.tanh())+self.patch_delta(h[:,1:]);return torch.cat((c,p.flatten(1)),1).reshape(*x.shape[:-1],2304)


def load_encoder(path,device='cuda'):
    ck=torch.load(path,map_location=device,weights_only=True);encoder=FrameEncoder(ck['projection']).to(device);encoder.load_state_dict(ck['model']);return encoder.eval()
