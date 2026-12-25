"""Differentiate the fixed turn of a causal camera/robot trajectory through a motor cost."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

MODES=('geometry','direct','frozen_geometry','frozen_direct')


def camera64(image):
    im=Image.fromarray(np.asarray(image,dtype=np.uint8)).convert('RGB')
    return np.array(im.resize((64,64),Image.Resampling.BILINEAR),copy=True)


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(3,16,4,stride=4),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Flatten(),nn.Linear(24*4*4,64),nn.LayerNorm(64),nn.Tanh())

    def forward(self,images):
        dims=images.shape[:-3];x=images.reshape(-1,64,64,3).permute(0,3,1,2)
        x=x.float().div(255) if images.dtype==torch.uint8 else x
        return self.layers(F.avg_pool2d(x,2)*2-1).reshape(*dims,64)


class PixelClock(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode;self.vision=ImageEncoder()
        self.mix=nn.Sequential(nn.Linear(256+23+64,64),nn.LayerNorm(64),nn.Tanh())
        self.rnn=nn.GRU(64,48,batch_first=True)
        self.proj=nn.Sequential(nn.Linear(48,32),nn.LayerNorm(32),nn.Tanh())
        self.register_buffer('mu',torch.zeros(279));self.register_buffer('sd',torch.ones(279))

    def context(self,z,q,prev):
        dq=torch.diff(q,dim=1,prepend=q[:,:1])
        return torch.cat((z,q,dq,prev),-1)

    def encoded_scores(self,pix,z,q,prev,drop_scene=False):
        ctx=((self.context(z,q,prev)-self.mu)/self.sd).clamp(-7,7)
        if drop_scene:
            yes=torch.rand((len(z),1,1),device=z.device)>=.15
            ctx=torch.cat([ctx[...,:256]*yes,ctx[...,256:]],-1)
        h=self.proj(self.rnn(self.mix(torch.cat([ctx,pix],-1)))[0])
        if 'direct' in self.mode:return 4*h[...,0]
        turns=[];t=torch.arange(h.shape[1],device=h.device)
        for lag in (2,4):
            old=h[:,(t-lag).clamp_min(0)];u=old-h[:,(t-2*lag).clamp_min(0)];v=h-old
            norm=u.norm(dim=-1)*v.norm(dim=-1)
            turns.append(((norm-(u*v).sum(-1))/(2*norm+1e-5)).clamp(0,1))
        return 8*(torch.stack(turns).mean(0)-.45)

    def logits(self,images,z,q,prev,drop_scene=False):
        age=torch.arange(6,10,device=z.device)
        return self.encoded_scores(self.vision(images),z,q,prev,drop_scene)[:,15+age]+.55*(age-8)


def probabilities(logit):
    hazard=F.pad(logit.sigmoid(),(0,1),value=1)
    return hazard*F.pad(1-hazard[:,:-1],(1,0),value=1).cumprod(1)


def choice(logit):return F.pad(logit>=0,(0,1),value=True).int().argmax(1)


def load_heads(root,device='cuda'):
    root=Path(root);folder=root/'models/L8';manifest=json.loads((folder/'native_lock.json').read_text())
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=manifest['model_code']:raise ValueError('Pixel runtime changed')
    out={}
    for mode in MODES:
        path=folder/(mode+'_s11.pt')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['weights'][mode]:raise ValueError('Pixel head hash changed')
        ck=torch.load(path,map_location=device,weights_only=True);net=PixelClock(mode).to(device).eval();net.load_state_dict(ck['state'])
        out[mode]=[(net,ck['threshold'])]
    return out


class Scheduler:
    """The simulator supplies the same uint8 exterior observation used by its motor."""
    def __init__(self,mode,bank):
        self.mode=mode;self.bank=bank;self.history=[];self.second=False;self.image=None
        self.needs_scene=mode!='fixed8'

    def observe_image(self,image):
        if self.mode!='fixed8':
            if self.image is not None:raise ValueError('A camera frame was not consumed')
            self.image=camera64(image)

    @torch.inference_mode()
    def tick(self,t,z,q,previous):
        phase=t%16
        if self.mode!='fixed8':
            if self.image is None:raise ValueError('Missing native exterior frame before action')
            raw=torch.as_tensor(self.image,device=z.device)
            obs=(z.float().reshape(-1),torch.as_tensor(q,device=z.device).float(),torch.as_tensor(previous,device=z.device).float(),
                 [net.vision(raw) for net,_ in self.bank])
            self.history=(self.history+[obs])[-31:];self.image=None
        if phase==0:self.second=False;return True,np.nan
        if self.second or phase<6:return False,np.nan
        if phase==10:cut=True;score=np.nan
        elif self.mode=='fixed8':cut=phase==8;score=np.nan
        else:
            n=16+phase;h=self.history[-n:];h=[h[0]]*(n-len(h))+h
            ctx=[torch.stack([v[j] for v in h])[None] for j in range(3)];scores=[]
            for j,(net,thr) in enumerate(self.bank):
                vision=torch.stack([v[3][j] for v in h])[None]
                scores.append(net.encoded_scores(vision,*ctx)[0,-1]+.55*(phase-8)-thr)
            score=float(torch.stack(scores).mean());cut=score>=0
        if cut:self.second=True
        return cut,score
