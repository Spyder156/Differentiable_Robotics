"""Trainable last camera block and a timestamped action-conditional spatial transport model."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class VisualTail(nn.Module):
    """Original INERTIA transformer block, original CLS/grid heads and source-only projections."""
    def __init__(self,reader):
        super().__init__()
        net=reader.net
        self.block=net.backbone.encoder.layer[-1];self.norm=net.backbone.layernorm
        self.cls=net.cls;self.grid=net.grid
        for k in ("mu2","basis2","mu3","basis3"):self.register_buffer(k,reader.proj[k])
    def forward(self,penultimate):
        # Actual last-block parameters, kept in FP32. AMP applies to the expensive dense operators.
        with torch.autocast("cuda",dtype=torch.bfloat16):
            hidden=self.norm(self.block(penultimate.float()))
            global_features=self.cls(hidden[:,0]).float()
            patch_features=self.grid(hidden[:,1:]).float()
        scene=(global_features-self.mu2)@self.basis2
        patch=(patch_features-self.mu3)@self.basis3
        return scene,patch.reshape(-1,16,16,32)

    def cells(self,hidden):
        scene,patch=self(hidden)
        grid=F.avg_pool2d(patch.permute(0,3,1,2),4).permute(0,2,3,1).reshape(-1,16,32)
        return torch.cat([scene[:,None],grid],1)


def warp(image,delta):
    # delta is *backward*: where each target output looks in the source, native 224-pixel units.
    axis=(torch.arange(16,device=image.device,dtype=torch.float32)+.5)/8-1
    yy,xx=torch.meshgrid(axis,axis,indexing="ij");grid=torch.stack([xx,yy],-1)[None]+delta/112
    return F.grid_sample(image.permute(0,3,1,2),grid,align_corners=False,padding_mode="border").permute(0,2,3,1)


class Transport(nn.Module):
    def __init__(self):
        super().__init__()
        self.control=nn.Sequential(nn.Linear(8*7+8+3,64),nn.SiLU(),nn.Linear(64,48))
        self.space=nn.Sequential(nn.Conv2d(32+2+48+32,96,3,padding=1),nn.GroupNorm(8,96),nn.SiLU(),
                                 nn.Conv2d(96,64,3,padding=1),nn.SiLU())
        self.flow=nn.Conv2d(64,2,1);self.innov=nn.Conv2d(64,32,1);self.reveal=nn.Conv2d(64,1,1)
        self.motor=nn.Sequential(nn.Linear(32*17,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,7))
        self.inverse=nn.Sequential(nn.Linear(32*17,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,4))

    @staticmethod
    def compact(scene,patch):
        avg=F.avg_pool2d(patch.permute(0,3,1,2),4).permute(0,2,3,1).reshape(-1,16,32)
        return torch.cat([scene[:,None],avg],1).flatten(1)

    def forward(self,scene,patch,actions,mask,method):
        duration=mask.sum(-1).float()*.05
        t=torch.stack([duration,torch.log1p(duration*20),duration.square()],-1)
        c=self.control(torch.cat([(actions*mask[...,None]).flatten(1),mask.float(),t],-1))
        ax=torch.linspace(-1,1,16,device=patch.device);yy,xx=torch.meshgrid(ax,ax,indexing="ij")
        xy=torch.stack([xx,yy],-1)[None].expand(len(c),-1,-1,-1)
        h=self.space(torch.cat([patch,xy,c[:,None,None].expand(-1,16,16,-1),scene[:,None,None].expand(-1,16,16,-1)],-1).permute(0,3,1,2))
        # Absolute pixel speed times actual elapsed seconds. The identity prior remains valid at dt=0.
        speed=self.flow(h).permute(0,2,3,1);delta=duration[:,None,None,None]*speed*15
        confidence=self.reveal(h).permute(0,2,3,1).sigmoid()
        residual=self.innov(h).permute(0,2,3,1)*confidence*duration[:,None,None,None]
        source=patch if method=="fixed_address" else warp(patch,delta)
        return source+residual,delta,residual,confidence


class TrunkStop(Exception):pass


@torch.inference_mode()
def penultimate(reader,images,batch=12):
    """Unchanged first eleven layers, same source preprocessing on camera true/perturbed views."""
    from PIL import Image
    if images.shape[1:3]!=(224,224):images=np.stack([np.asarray(Image.fromarray(x).resize((224,224),Image.Resampling.BICUBIC)) for x in images])
    grabbed=[]
    def intercept(_module,args):
        grabbed.append(args[0].half());raise TrunkStop()
    handle=reader.net.backbone.encoder.layer[-1].register_forward_pre_hook(intercept)
    try:
        for a in range(0,len(images),batch):
            rgb=torch.as_tensor(images[a:a+batch],device="cuda").permute(0,3,1,2).float()/255
            try:
                with torch.autocast("cuda",dtype=torch.bfloat16):reader.net((rgb-reader.mean)/reader.sd)
                raise RuntimeError("last camera block was not reached")
            except TrunkStop:pass
    finally:handle.remove()
    return torch.cat(grabbed)
