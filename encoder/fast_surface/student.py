"""A streaming RGB-to-anchor encoder with one instruction encoding per episode."""
from hashlib import sha256
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn

DATA=Path('/workspace/aktok')
ROOT=DATA/'fast_surface'
LAGS=(0,1,2,4,8,16)
MODES=('semantic_motion','frame','latent_only','language_clock','start_anchor')
SEEDS=(11,22,33)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def resize(image):
    image=Image.fromarray(image)
    if image.size!=(224,224):
        image=image.resize((224,224),Image.Resampling.BICUBIC)
    return np.asarray(image.resize((64,64),Image.Resampling.BILINEAR))


class SmallSurface(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        layers=[]
        for c,d in [(3,24),(24,32),(32,48),(48,64)]:
            layers.extend((nn.Conv2d(c,d,3,stride=2,padding=1,bias=False),nn.GroupNorm(8,d),nn.SiLU()))
        self.image=nn.Sequential(*layers,nn.Flatten(),nn.Linear(4*4*64,144),nn.LayerNorm(144))
        self.goal=nn.Sequential(nn.Linear(512,144),nn.LayerNorm(144))
        self.phase=nn.Linear(10,144)
        self.query=nn.Linear(144*3,144)
        self.key=nn.Linear(144,144,bias=False)
        self.anchor=nn.Linear(256,144,bias=False)
        self.mix=nn.Sequential(nn.Linear(144*5,320),nn.LayerNorm(320),nn.SiLU(),nn.Linear(320,320),nn.SiLU())
        self.output=nn.Linear(320,256)
        self.action=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,7))
        self.register_buffer('periods',torch.tensor([32.,64.,128.,256.,512.]))
        self.register_buffer('mean',torch.zeros(256));self.register_buffer('std',torch.ones(256))

    def visual(self,rgb):
        # B,T,64,64,3 uint8; numeric conversion and normalization are identical online.
        b,t=rgb.shape[:2]
        if self.mode=='language_clock':return self.mean.new_zeros(b,t,144)
        x=rgb.reshape(-1,64,64,3).permute(0,3,1,2).float()/127.5-1
        return self.image(x).reshape(b,t,-1)

    def mix_observations(self,v,goal,ticks,anchors,last_only=False):
        b,t,d=v.shape
        end=torch.arange(t,device=v.device)
        if last_only:end=end[-1:]
        current=v[:,end];ticks=ticks[:,end]
        angle=2*torch.pi*ticks.float()[:,:,None]/self.periods
        pos=self.phase(torch.cat((angle.sin(),angle.cos()),-1))
        lang=goal[:,None].expand(-1,len(end),-1)
        context_index=(end[:,None]-torch.tensor(LAGS,device=v.device)).clamp_min(0)
        previous=current[:,:,None].expand(-1,-1,len(LAGS),-1) if self.mode=='frame' else v[:,context_index]
        query=self.query(torch.cat((current,lang,pos),-1))
        weight=(self.key(previous)*query[:,:,None]).sum(-1).mul(d**-.5).softmax(-1)
        context=(weight[:,:,:,None]*previous).sum(2)
        anchor=(anchors-self.mean)/self.std if self.mode=='start_anchor' else torch.zeros_like(anchors)
        c=self.mix(torch.cat((current,context,current-context,lang,pos+self.anchor(anchor)[:,None]),-1))
        z=self.output(c)+anchor[:,None]
        if self.mode=='start_anchor':z=torch.where((ticks==0)[:,:,None],anchor[:,None],z)
        return z,self.action(z)

    def forward(self,rgb,words,ticks,anchors):
        return self.mix_observations(self.visual(rgb),self.goal(words),ticks,anchors)


class Stream:
    def __init__(self,model):
        self.model=model.eval();self.device=model.mean.device

    @torch.inference_mode()
    def reset(self,language,z0=None):
        self.language=self.model.goal(torch.as_tensor(language,device=self.device).float().reshape(1,512))
        if self.model.mode=='start_anchor' and z0 is None:raise ValueError('This hybrid encoder requires one true initial camera anchor')
        self.z0=self.model.mean[None] if z0 is None else torch.as_tensor(z0,device=self.device).float().reshape(1,256)
        self.history=[];self.t=0

    @torch.inference_mode()
    def observe(self,image):
        raw=torch.as_tensor(np.array(resize(image),copy=True),device=self.device)[None,None]
        v=self.model.visual(raw)
        self.history=(self.history+[v])[-17:]
        t=torch.arange(self.t+1-len(self.history),self.t+1,device=self.device)[None]
        z,_=self.model.mix_observations(torch.cat(self.history,dim=1),self.language,t,self.z0,last_only=True);self.t+=1
        return z[0,-1]*self.model.std+self.model.mean

