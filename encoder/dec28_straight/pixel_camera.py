"""The action-free camera path. Its trainable tail is an actual DINO transformer block."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Model
from straight_model import VisualEncoder


class PrefixFinished(Exception):
    pass


class PixelCamera(nn.Module):
    def __init__(self, backbone, projection):
        super().__init__()
        self.backbone=Dinov2Model.from_pretrained(str(backbone),local_files_only=True).eval()
        self.backbone.requires_grad_(False)
        with np.load(projection) as f:
            for k in ('mu0','basis0','mu1','basis1'):
                self.register_buffer(k,torch.as_tensor(f[k]))
        self.encoder=VisualEncoder(False)

    @torch.no_grad()
    def prefix(self,rgb):
        x=torch.as_tensor(rgb,device=self.mu0.device).permute(0,3,1,2).float()/255.
        x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        chunks=[]
        def capture(module,args):
            chunks.append(args[0].detach())
            raise PrefixFinished
        handle=self.backbone.encoder.layer[-1].register_forward_pre_hook(capture)
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for part in x.split(32):
                    try:self.backbone(pixel_values=part)
                    except PrefixFinished:pass
        finally:handle.remove()
        return torch.cat(chunks)

    def cells(self,h):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x=self.backbone.layernorm(self.backbone.encoder.layer[-1](h.to(torch.bfloat16)))
            grid=F.adaptive_avg_pool2d(x[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4).permute(0,2,3,1).reshape(-1,16,768)
        scene=(x[:,0].float()-self.mu0)@self.basis0
        grid=(grid.float()-self.mu1)@self.basis1
        return torch.cat([scene[:,None],grid],1)

    def from_rgb(self,rgb):
        return self.encoder(self.cells(self.prefix(rgb)))

    def load_continuation(self,checkpoint):
        ck=torch.load(checkpoint,weights_only=True,map_location=self.mu0.device)
        self.encoder.load_state_dict(ck['encoder'])
        if ck['adapt']:
            self.backbone.encoder.layer[-1].load_state_dict(ck['block'])
            self.backbone.layernorm.load_state_dict(ck['layernorm'])
        return self.eval()

