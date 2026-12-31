"""INERTIA stereo observations with explicitly goal-conditioned temporal attention."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2Config, Dinov2Model
from attention_motor import Refiner, WIDTH

class Camera(nn.Module):
    def __init__(self, root):
        super().__init__()
        config = Dinov2Config.from_json_file(str(root / "dinov2_base_config.json"))
        self.backbone = Dinov2Model(config)
        self.cls = nn.Sequential(nn.Linear(768, 512), nn.GELU(), nn.Linear(512, 256))
        self.grid = nn.Linear(768, 128)
        ck = torch.load(root / "encoder_v1c/encoder_v1c_step6000.pt", weights_only=True, map_location="cpu")
        self.backbone.load_state_dict(ck["backbone"])
        self.cls.load_state_dict(ck["head_cls"])
        self.grid.load_state_dict(ck["head_grid"])
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None,:,None,None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None,:,None,None])

    @torch.no_grad()
    def prefix(self, images):
        x = images.permute(0,3,1,2).float() / 255
        x = F.interpolate(x, (112,112), mode="bicubic", align_corners=False, antialias=True).clamp(0,1)
        x = self.backbone.embeddings((x-self.mean)/self.std)
        for block in self.backbone.encoder.layer[:-1]:
            x = block(x)
        return x

class CameraTail(nn.Module):
    def __init__(self, camera):
        super().__init__()
        self.block = camera.backbone.encoder.layer[-1]
        self.norm = camera.backbone.layernorm
        self.cls = camera.cls
        self.grid = camera.grid

    def forward(self, hidden):
        x = self.norm(self.block(hidden))
        grid = x[:,1:].reshape(-1,8,8,768).permute(0,3,1,2)
        patches = self.grid(F.avg_pool2d(grid,4).flatten(2).transpose(1,2))
        return torch.cat([self.cls(x[:,0])[:,None].expand(-1,4,-1), patches],-1)

class InertiaRefiner(Refiner):
    def __init__(self, words):
        super().__init__(2)
        del self.visual
        self.project = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, WIDTH))
        self.language = nn.Sequential(nn.LayerNorm(words.shape[1]), nn.Linear(words.shape[1],WIDTH))
        self.register_buffer("words",words)

    def observe(self, inputs):
        regions, task = inputs
        batch = len(regions)
        goal = self.language(self.words[task])
        x = self.project(regions.to(self.region.dtype)) + self.region[None,None] + self.time[None,:,None,None] + goal[:,None,None,None,:]
        x = x.reshape(batch,24,WIDTH)
        norm = self.visual_norm(x)
        x = x + self.visual_mix(norm,norm,norm,attn_mask=self.obs_mask,need_weights=False)[0]
        return x,x.reshape(batch,3,8,WIDTH).mean(2)
