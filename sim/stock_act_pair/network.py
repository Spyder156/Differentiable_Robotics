"""Unchanged LeRobot ACT CVAE with optional causal observation mixing and schedule learning."""
from collections import deque
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from lerobot.configs.types import FeatureType, PolicyFeature, NormalizationMode
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

W=96
K=20
SIZE=64
OBS='observation.state'
ENV='observation.environment_state'
CAM=('observation.images.exterior','observation.images.wrist')


@lru_cache(None)
def calendars(t,n):
    if not n:return int(t==0)
    if not n<=t<=20*n:return 0
    return sum(calendars(t-g,n-1) for g in range(1,21))

@lru_cache(None)
def choices(phase,age,rem):
    if not rem:return 0,int(60-phase+age<=20)
    yes=calendars(60-phase,rem) if age<=20 else 0
    wait=sum(calendars(60-phase+age-g,rem) for g in range(age+1,21))
    assert yes+wait
    return yes,wait


class FeatureInput(nn.Module):
    """Identity bridge to reuse the exact upstream ResNet result at multiple plan openings."""
    def forward(self,x):
        return {'feature_map':x}


def factory(device='cpu'):
    # Identity feature transforms here: loader applies the same source-only normalization
    # to both images, measured state and targets. Upstream training loss runs unchanged.
    features={n:PolicyFeature(FeatureType.VISUAL,(3,SIZE,SIZE)) for n in CAM}
    features.update({OBS:PolicyFeature(FeatureType.STATE,(8,)),ENV:PolicyFeature(FeatureType.ENV,(W,))})
    cfg=ACTConfig(device=device,input_features=features,output_features={'action':PolicyFeature(FeatureType.ACTION,(7,))},
            normalization_mapping={k:NormalizationMode.IDENTITY for k in ('VISUAL','STATE','ENV','ACTION')},
            pretrained_backbone_weights=None,vision_backbone='resnet18',use_vae=True,latent_dim=32,dim_model=W,
            n_encoder_layers=2,n_decoder_layers=1,n_vae_encoder_layers=2,n_heads=4,dim_feedforward=512,dropout=0.,
            chunk_size=K,n_action_steps=10,kl_weight=10.)
    return ACTPolicy(cfg)


class PairedACT(nn.Module):
    def __init__(self,mode,device='cpu'):
        super().__init__()
        if mode not in ('stock','mixed','turn'):raise ValueError(mode)
        self.mode=mode
        self.stock=factory(device)
        self.vision=self.stock.model.backbone
        self.stock.model.backbone=FeatureInput()
        # Include identically initialized optional modules in all files. Stock has
        # zero effective extra parameters: none of these are used in its predictions.
        self.camera=nn.Linear(512,W)
        self.sense=nn.Linear(8,W)
        self.goal=nn.Linear(W,W,bias=False)
        self.region=nn.Parameter(torch.randn(8,W)*.02)
        self.temporal=nn.GRU(W,W,batch_first=True)
        self.fuse=nn.Linear(W,W,bias=False);nn.init.zeros_(self.fuse.weight)
        self.reference=nn.Sequential(nn.Linear(W+7+1,W),nn.GELU(),nn.Linear(W,W))
        self.mix=nn.Sequential(nn.LayerNorm(W),nn.Linear(W,W),nn.GELU(),nn.Linear(W,W))
        self.register_buffer('qm',torch.zeros(8));self.register_buffer('qs',torch.ones(8))
        self.register_buffer('am',torch.zeros(7));self.register_buffer('astd',torch.ones(7))
        self.register_buffer('im_mean',torch.zeros(2,3));self.register_buffer('im_std',torch.ones(2,3))

    def camera_features(self,rgb):
        # B x T x 2 x H x W x RGB -> B x T x 2 x 512 x 2 x 2
        b,t=rgb.shape[:2]
        x=rgb.permute(0,1,2,5,3,4).float()/255
        x=(x-self.im_mean[None,None,:,:,None,None])/self.im_std[None,None,:,:,None,None]
        v=self.vision(x.flatten(0,2))['feature_map']
        return v.reshape(b,t,2,*v.shape[1:])

    def path(self,v,q,goal):
        # All emissions at t use the five native observations ending at t, with
        # left padding at episode start. The GRU is reset at the start of each
        # five-frame causal window; deployment uses the identical construction.
        tokens=self.camera(v.permute(0,1,2,4,5,3).flatten(2,4))+self.region
        cond=self.sense(q)+self.goal(goal)[:,None]
        attn=(tokens*cond[:,:,None]).sum(-1).mul(W**-.5).softmax(-1)
        x=(attn.unsqueeze(-1)*tokens).sum(2)+cond
        return self.temporal(x)[0]

    def path_emissions(self,v,q,goal):
        # Input history length nine. Emit at lags 4,2,0 from 3 separate windows,
        # so each state agrees exactly with its own online emission.
        return torch.stack([self.path(v[:,i:i+5],q[:,i:i+5],goal)[:,-1] for i in (0,2,4)],dim=1)

    def batch(self,v,q,goal,latest=None,target=None,padding=None):
        g=goal if self.mode=='stock' else goal+self.fuse(latest)
        data={OBS:q,ENV:g,CAM[0]:v[:,0],CAM[1]:v[:,1]}
        if target is not None:data.update(action=target,action_is_pad=padding)
        return data

    def predict(self,batch):
        raw=dict(batch);raw['observation.images']=[raw[k] for k in CAM]
        return self.stock.model(raw)

    def score(self,z,held,age):
        p=z+self.mix(z);u=p[:,1]-p[:,0];v=p[:,2]-p[:,1]
        bend=(F.normalize(v,dim=-1)-F.normalize(u,dim=-1))*((u.norm(dim=-1)>1e-6)&(v.norm(dim=-1)>1e-6))[:,None]
        ref=self.reference(torch.cat((p[:,1],held,age[:,None].float()/20),dim=1))
        return ((bend*F.normalize(ref,dim=-1)).sum(-1)*math.sqrt(W)).clamp(-8,8)


class NativePolicy:
    def __init__(self,ckpt,device='cuda',schedule=None):
        c=torch.load(ckpt,map_location='cpu',weights_only=True)
        self.net=PairedACT(c['mode'],device).to(device);self.net.load_state_dict(c['state']);self.net.eval()
        self.device=device;self.goal_map=c['goals'];self.schedule=schedule or ('turn' if c['mode']=='turn' else 'fixed')
        self.reset(0)

    def reset(self,seed=0):
        self.vision=deque(maxlen=9);self.state=deque(maxlen=9);self.plan=None;self.last=None;self.tick=0;self.seed=seed

    @torch.inference_mode()
    def step(self,front,wrist,q,instruction):
        from PIL import Image
        n=self.net;t=self.tick;phase=t%60
        pixels=np.stack([np.asarray(Image.fromarray(x).resize((SIZE,SIZE),Image.Resampling.BICUBIC)) for x in (front,wrist)])
        vv=n.camera_features(torch.as_tensor(pixels,device=self.device)[None,None])[0,0]
        qq=(torch.as_tensor(q,device=self.device).float()-n.qm)/n.qs
        self.vision.append(vv);self.state.append(qq)
        v=torch.stack(([self.vision[0]]*9+list(self.vision))[-9:])[None]
        qs=torch.stack(([self.state[0]]*9+list(self.state))[-9:])[None]
        goal=qq.new_zeros(1,W);goal[0,self.goal_map[instruction]]=1.
        p=n.path_emissions(v,qs,goal) if n.mode!='stock' else None
        if phase==0:
            self.left=6;launch=True
        elif self.schedule=='fixed':launch=(t%10)==0
        else:
            age=t-self.last;yes,no=choices(phase,age,self.left)
            if yes and no:
                a=self.plan[min(age,19)][None]
                energy=0. if self.schedule=='neutral' else float(n.score(p,a,qq.new_tensor([age])))
                u=(int.from_bytes(hashlib.sha256(f'act-scratch/{self.seed}/{t}'.encode()).digest()[:8],'big')+.5)/2**64
                launch=u<1/(1+math.exp(-math.log(yes/no)-energy))
            else:launch=bool(yes)
        if launch:
            batch=n.batch(vv[None],qq[None],goal,p[:,-1] if p is not None else None)
            self.plan=n.predict(batch)[0][0];self.last=t;self.left-=1
        age=t-self.last;assert 0<=age<K
        raw=self.plan[age]*n.astd+n.am
        action=raw.clamp(-1,1).cpu().numpy().copy();action[-1]=1. if action[-1]>0 else -1.
        self.tick+=1
        return action,{'start':launch,'age':age,'ticks':t}
