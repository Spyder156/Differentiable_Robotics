"""Match the intact actor's inputs, regional readout and motor while reducing only visual backbone size."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from model import PixelActor,MiniInertia
from intact import IntactPolicy


class BridgeCamera(MiniInertia):
    def __init__(self):
        super().__init__();self.side=112;self.pos=nn.Parameter(torch.zeros(1,65,64));del self.global_head,self.spatial_head
        self.head_cls=nn.Sequential(nn.Linear(64,512),nn.GELU(),nn.Linear(512,256));self.head_grid=nn.Linear(64,128)
        self.read_cls=nn.Linear(256,32);self.read_grid=nn.Linear(128,32)

    def restore(self,path):
        source=MiniInertia();source.from_source(path)
        for group in ('patch','blocks','norm'):getattr(self,group).load_state_dict(getattr(source,group).state_dict())
        ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        with torch.no_grad():
            self.cls.copy_(source.cls);raw=ck['backbone']['embeddings.position_embeddings'][:,:,:64]
            grid=F.interpolate(raw[:,1:].reshape(1,37,37,64).permute(0,3,1,2),size=(8,8),mode='bicubic',align_corners=False,antialias=True)
            self.pos.copy_(torch.cat((raw[:,:1],grid.flatten(2).transpose(1,2)),1))
            self.head_cls[0].weight.copy_(ck['head_cls']['0.weight'][:,:64]*math.sqrt(12));self.head_cls[0].bias.copy_(ck['head_cls']['0.bias'])
            self.head_cls[2].load_state_dict({k:ck['head_cls']['2.'+k]for k in ('weight','bias')})
            self.head_grid.weight.copy_(ck['head_grid']['weight'][:,:64]*math.sqrt(12));self.head_grid.bias.copy_(ck['head_grid']['bias'])

    def forward(self,rgb):
        shape=rgb.shape[:-3];assert rgb.shape[-3:]==(112,112,3)
        x=rgb.reshape(-1,112,112,3).permute(0,3,1,2).float()/255;p=self.patch((x-self.mu)/self.sd).flatten(2).transpose(1,2)
        h=torch.cat((self.cls.expand(len(x),-1,-1),p),1)+self.pos
        for block in self.blocks:h=block(h)
        h=self.norm(h);grid=F.adaptive_avg_pool2d(h[:,1:].transpose(1,2).reshape(-1,64,8,8),4).flatten(2).transpose(1,2)
        return torch.cat((self.read_cls(self.head_cls(h[:,:1])),self.read_grid(self.head_grid(grid))),1).reshape(*shape,17,32)


class BridgeActor(PixelActor):
    def __init__(self,mode):super().__init__(mode);self.camera=BridgeCamera()


class BridgePolicy(IntactPolicy):
    @classmethod
    def load(cls,path,device='cuda'):
        ck=torch.load(path,map_location='cpu',weights_only=True);m=BridgeActor(ck['mode']);m.load_state_dict(ck['state']);return cls(m.to(device),device)
