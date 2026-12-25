"""Exterior-only visual student with a frozen DINO prefix and trainable final block."""
import copy
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Model

DATA = Path('/workspace/aktok')
ROOT = DATA / 'inertia_multiview'
MODES = ('single', 'synchronized', 'shuffled')
SEEDS = (11, 22, 33)


def digest(path):
    with Path(path).open('rb') as source:
        return sha256(source.read()).hexdigest()


def backbone():
    return Dinov2Model.from_pretrained('facebook/dinov2-base', local_files_only=True).cuda().eval()


def pixels(images):
    x = torch.as_tensor(np.ascontiguousarray(images), device='cuda').permute(0, 3, 1, 2).float() / 255
    return (x - x.new_tensor([.485,.456,.406])[None,:,None,None]) / x.new_tensor([.229,.224,.225])[None,:,None,None]


class StopBeforeTail(Exception):
    pass


class Prefix:
    def __init__(self, base):
        self.base = base
        self.hidden = None
        self.hook = base.encoder.layer[-1].register_forward_pre_hook(self.capture)

    def capture(self, module, args):
        self.hidden = args[0].detach()
        raise StopBeforeTail

    @torch.no_grad()
    def __call__(self, images):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            try:
                self.base(pixel_values=pixels(images))
            except StopBeforeTail:
                h, self.hidden = self.hidden, None
                return h
        raise RuntimeError('DINO tail did not run')


class Camera(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.block = copy.deepcopy(base.encoder.layer[-1])
        self.norm = copy.deepcopy(base.layernorm)
        rng = torch.Generator().manual_seed(39171)
        self.register_buffer('cls_map',torch.linalg.qr(torch.randn(768,64,generator=rng))[0])
        self.register_buffer('patch_map',torch.linalg.qr(torch.randn(768,8,generator=rng))[0])
        self.residual = nn.Sequential(nn.LayerNorm(192),nn.Linear(192,384),nn.GELU(),nn.Linear(384,192))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self,h):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h = self.norm(self.block(h))
            patch = h[:,1:].reshape(-1,16,16,768).permute(0,3,1,2)
            grid = F.adaptive_avg_pool2d(patch,4).flatten(2).transpose(1,2)
            z = torch.cat((h[:,0] @ self.cls_map,(grid @ self.patch_map).flatten(1)),1)
            return (z + self.residual(z)).float()


class TrainingHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.view = nn.Sequential(nn.LayerNorm(192),nn.Linear(192,256),nn.GELU(),nn.Linear(256,192))
        self.dynamic = nn.Sequential(nn.LayerNorm(192),nn.Linear(192,256),nn.GELU(),nn.Linear(256,192))
        self.motor = nn.Sequential(nn.Linear(384,256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,15))


def shifted(image,dx,dy):
    h,w = image.shape[:2]
    x = np.pad(image,((2,2),(2,2),(0,0)),mode='reflect')
    return x[2-dy:2-dy+h,2-dx:2-dx+w]

