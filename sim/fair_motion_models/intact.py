"""The original full-width v1c image model, followed by a shared learned regional projection."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from transformers import Dinov2Config, Dinov2Model
from model import PixelActor,PixelPolicy


class IntactCamera(nn.Module):
    def __init__(self,side=112):
        super().__init__();self.side=side
        self.backbone=Dinov2Model(Dinov2Config(image_size=518,patch_size=14))
        self.head_cls=nn.Sequential(nn.Linear(768,512),nn.GELU(),nn.Linear(512,256))
        self.head_grid=nn.Linear(768,128)
        self.read_cls=nn.Linear(256,32);self.read_grid=nn.Linear(128,32)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('sd',torch.tensor([.229,.224,.225])[None,:,None,None])

    def restore(self,path):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        self.backbone.load_state_dict(ck['backbone']);self.head_cls.load_state_dict(ck['head_cls']);self.head_grid.load_state_dict(ck['head_grid'])

    def forward(self,rgb):
        shape=rgb.shape[:-3];assert rgb.shape[-3:]==(self.side,self.side,3)
        x=rgb.reshape(-1,self.side,self.side,3).permute(0,3,1,2).float()/255
        y=self.backbone(pixel_values=(x-self.mean)/self.sd).last_hidden_state
        p=y[:,1:].transpose(1,2).reshape(len(x),768,self.side//14,self.side//14)
        grid=F.adaptive_avg_pool2d(p,4).reshape(len(x),768,16).transpose(1,2)
        return torch.cat((self.read_cls(self.head_cls(y[:,:1])),self.read_grid(self.head_grid(grid))),1).reshape(*shape,17,32)


class IntactActor(PixelActor):
    def __init__(self,mode,side=112):
        super().__init__(mode);self.camera=IntactCamera(side)


class IntactPolicy(PixelPolicy):
    @classmethod
    def load(cls,path,device='cuda'):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        m=IntactActor(ck['mode'],ck['side']);m.load_state_dict(ck['state']);return cls(m.to(device),device)

    @torch.inference_mode()
    def step(self,front_rgb,wrist_rgb,q,previous,language,tick,force_start=None):
        side=self.model.camera.side
        rgb=[np.asarray(Image.fromarray(x).convert('RGB').resize((side,side),Image.Resampling.BICUBIC)).copy()for x in (front_rgb,wrist_rgb)]
        f,w=self.model.frame_tokens(*(torch.as_tensor(v,device=self.device)[None]for v in rgb))
        return self.step_tokens(f[0],w[0],q,previous,language,tick,force_start)
