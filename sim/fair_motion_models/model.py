"""Trainable dual-pixel miniature, causal action decoder, and free renewal policy."""
import math
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

try:
    from sim.matched_dual_actor.model import DualActor, WIDTH, HISTORY, HORIZON
except ModuleNotFoundError:
    from prior_actor import DualActor, WIDTH, HISTORY, HORIZON

MIN_AGE,MAX_AGE,SIZE=3,20,56
MODES=('fixed','direct','turn','conventional')


def resize_rgb(frame):
    im=frame if isinstance(frame,Image.Image) else Image.fromarray(np.asarray(frame,dtype=np.uint8))
    return np.asarray(im.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()


class SpatialBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=nn.LayerNorm(64,eps=1e-6);self.norm2=nn.LayerNorm(64,eps=1e-6)
        self.qkv=nn.Linear(64,192);self.proj=nn.Linear(64,64)
        self.fc1=nn.Linear(64,256);self.fc2=nn.Linear(256,64)
        self.scale1=nn.Parameter(torch.ones(64));self.scale2=nn.Parameter(torch.ones(64))

    def forward(self,x):
        q,k,v=self.qkv(self.norm1(x)).chunk(3,-1)
        y=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None])[:,0]
        x=x+self.scale1*self.proj(y)
        return x+self.scale2*self.fc2(F.gelu(self.fc1(self.norm2(x))))


class MiniInertia(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch=nn.Conv2d(3,64,14,stride=14)
        self.cls=nn.Parameter(torch.zeros(1,1,64));self.pos=nn.Parameter(torch.zeros(1,17,64))
        self.blocks=nn.ModuleList([SpatialBlock(),SpatialBlock()]);self.norm=nn.LayerNorm(64,eps=1e-6)
        self.global_head=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,32))
        self.spatial_head=nn.Linear(64,32)
        self.register_buffer('mu',torch.tensor([.485,.456,.406]).reshape(1,3,1,1))
        self.register_buffer('sd',torch.tensor([.229,.224,.225]).reshape(1,3,1,1))

    @torch.no_grad()
    def from_source(self,path):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        b=ck['backbone']
        def copy_vec(p,v):p.copy_(v.reshape(-1)[:p.numel()].reshape_as(p))
        def linear(layer,w,bias):
            o,i=layer.weight.shape
            layer.weight.copy_(w[:o,:i]*math.sqrt(w.shape[1]/i))
            copy_vec(layer.bias,bias)
        self.patch.weight.copy_(b['embeddings.patch_embeddings.projection.weight'][:64])
        copy_vec(self.patch.bias,b['embeddings.patch_embeddings.projection.bias'])
        self.cls.copy_(b['embeddings.cls_token'][:,:,:64])
        pos=b['embeddings.position_embeddings'][:,:,:64]
        grid=F.interpolate(pos[:,1:].reshape(1,37,37,64).permute(0,3,1,2),size=(4,4),mode='bicubic',align_corners=False,antialias=True)
        self.pos.copy_(torch.cat((pos[:,:1],grid.flatten(2).transpose(1,2)),1))
        for block,n in zip(self.blocks,(0,11)):
            s='encoder.layer.'+str(n)+'.'
            for norm in ('norm1','norm2'):
                for key in ('weight','bias'):copy_vec(getattr(getattr(block,norm),key),b[s+norm+'.'+key])
            ww=[];bb=[]
            for q in ('q_proj','k_proj','v_proj'):
                ww.append(b[s+'attention.'+q+'.weight'][:64,:64]*math.sqrt(12));bb.append(b[s+'attention.'+q+'.bias'][:64])
            block.qkv.weight.copy_(torch.cat(ww));block.qkv.bias.copy_(torch.cat(bb))
            for dest,src in [(block.proj,'attention.o_proj'),(block.fc1,'mlp.fc1'),(block.fc2,'mlp.fc2')]:
                linear(dest,b[s+src+'.weight'],b[s+src+'.bias'])
            for i in (1,2):copy_vec(getattr(block,'scale'+str(i)),b[s+f'layer_scale{i}.lambda1'])
        for key in ('weight','bias'):copy_vec(getattr(self.norm,key),b['layernorm.'+key])
        for i in (0,2):linear(self.global_head[i],ck['head_cls'][str(i)+'.weight'],ck['head_cls'][str(i)+'.bias'])
        linear(self.spatial_head,ck['head_grid']['weight'],ck['head_grid']['bias'])

    def forward(self,rgb):
        assert rgb.dtype==torch.uint8 and rgb.shape[-3:]==(SIZE,SIZE,3)
        shape=rgb.shape[:-3];img=rgb.reshape(-1,SIZE,SIZE,3).permute(0,3,1,2).float()/255
        patches=self.patch((img-self.mu)/self.sd).flatten(2).transpose(1,2)
        x=torch.cat((self.cls.expand(len(patches),-1,-1),patches),1)+self.pos
        for block in self.blocks:x=block(x)
        x=self.norm(x);out=torch.cat((self.global_head(x[:,:1]),self.spatial_head(x[:,1:])),1)
        return out.reshape(*shape,17,32)


class PixelActor(DualActor):
    def __init__(self,mode):
        assert mode in MODES
        super().__init__('fixed' if mode=='conventional' else mode)
        self.mode=mode;self.camera=MiniInertia()
        self.queries=nn.Parameter(torch.randn(20,64)*.05)
        self.conv_memory=nn.Linear(WIDTH,4*64);self.conv_attention=nn.MultiheadAttention(64,4,batch_first=True)
        self.conv_post=nn.Sequential(nn.Linear(20*7+WIDTH,96),nn.SiLU(),nn.Linear(96,32))
        self.conv_latent=nn.Linear(16,64)
        self.conv_output=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,96),nn.GELU(),nn.Linear(96,7))
        self.register_buffer('threshold',torch.zeros(()))
        self.register_buffer('query_price',torch.tensor(.04))

    def frame_tokens(self,front,wrist):
        together=torch.stack((front,wrist),dim=-4)
        with torch.autocast(device_type=front.device.type,dtype=torch.bfloat16,enabled=front.device.type=='cuda'):
            z=self.camera(together)
        return z[...,0,:,:].float(),z[...,1,:,:].float()

    def encode_tokens(self,front,wrist,q,previous,language):
        return super().encode(front,wrist,q,previous,language)

    def encode(self,front,wrist,q,previous,language):
        a,b=self.frame_tokens(front,wrist)
        return self.encode_tokens(a,b,q,previous,language)

    def conventional(self,h,target=None):
        shape=h.shape[:-1];flat=h.reshape(-1,WIDTH)
        if target is None:
            z=flat.new_zeros((len(flat),16));kl=flat.new_zeros(())
        else:
            y=self.norm('a',target).reshape(len(flat),140)
            mu,logvar=self.conv_post(torch.cat((flat,y),-1)).chunk(2,-1)
            logvar=logvar.clamp(-8,5)
            z=mu+(logvar*.5).exp()*torch.randn_like(mu)
            kl=.5*(mu.square()+logvar.exp()-1-logvar).mean()
        queries=self.queries[None]+self.conv_latent(z)[:,None]
        memory=self.conv_memory(flat).reshape(-1,4,64)
        v=self.conv_attention(queries,memory,memory,need_weights=False)[0]
        return self.conv_output(queries+v).reshape(*shape,20,7),kl

    def forecasts(self,h):
        if self.mode=='conventional':return self.conventional(h)[0]
        return super().forecasts(h)

    def logit(self,h,anchor,stage,plan):
        b=torch.arange(h.shape[0],device=h.device)[:,None]
        lag=torch.tensor([4,2,0],device=h.device)
        ages=(stage[...,None]-lag).clamp_min(0)
        indices=((anchor-stage)[...,None]+ages).clamp_min(0)
        mask=torch.arange(HORIZON,device=h.device)>=ages[...,None]
        left=self.norm('a',plan)[:,None,None]*mask[...,None]
        order=torch.cat((left,mask[...,None]),-1).flatten(-2)
        age=ages.float()/HORIZON
        pc=self.plan(torch.cat((order,age[...,None],(1-age)[...,None]),-1))
        x=h[b[...,None],indices]
        path=x+self.path(torch.cat((x,pc),-1))
        ref=F.normalize(self.direction(pc[:,:,-1]+.5*(path[:,:,0]+path[:,:,1])).float(),dim=-1)
        if self.mode=='turn':
            incoming=F.normalize((path[:,:,1]-path[:,:,0]).float(),dim=-1,eps=1e-5)
            outgoing=F.normalize((path[:,:,2]-path[:,:,1]).float(),dim=-1,eps=1e-5)
            signal=outgoing-incoming
        else:signal=F.normalize(path[:,:,-1].float(),dim=-1,eps=1e-5)
        return math.sqrt(WIDTH)*(ref*signal).sum(-1)+self.offset+.20*(stage.float()-10)


class PixelPolicy:
    def __init__(self,model,device):
        self.model=model.eval();self.device=device;self.reset()

    @classmethod
    def load(cls,path,device='cuda'):
        ck=torch.load(path,map_location=device,weights_only=True)
        m=PixelActor(ck['mode']).to(device);m.load_state_dict(ck['state']);return cls(m,device)

    def reset(self):
        self.history=deque(maxlen=HISTORY);self.last_tick=-1;self.held=None;self.launch_tick=None

    @torch.inference_mode()
    def step(self,front_rgb,wrist_rgb,q,previous,language,tick,force_start=None):
        images=[torch.as_tensor(resize_rgb(x),device=self.device)[None] for x in (front_rgb,wrist_rgb)]
        f,w=self.model.frame_tokens(*images)
        return self.step_tokens(f[0],w[0],q,previous,language,tick,force_start)

    @torch.inference_mode()
    def step_tokens(self,front,wrist,q,previous,language,tick,force_start=None):
        to=lambda v:torch.as_tensor(v,device=self.device).float()
        tick=int(tick);assert tick==self.last_tick+1
        self.last_tick=tick;self.history.append(tuple(to(x).clone()for x in (front,wrist,q,previous)))
        hist=[self.history[0]]*(HISTORY-len(self.history))+list(self.history)
        h=self.model.encode_tokens(*(torch.stack(x)[None] for x in zip(*hist)),to(language).reshape(1,512))
        age=0 if self.held is None else tick-self.launch_tick
        u=None
        if self.held is None:launch=True
        elif force_start is not None:
            launch=bool(force_start)
            assert (not launch or MIN_AGE<=age<=MAX_AGE) and (launch or age<MAX_AGE),(tick,age,launch)
        elif self.model.mode in ('fixed','conventional'):launch=age==10
        elif age<MIN_AGE:launch=False
        elif age==MAX_AGE:launch=True
        else:
            a=torch.tensor([[HISTORY-1]],device=self.device);s=torch.full_like(a,age)
            u=float(self.model.logit(h,a,s,self.held[None])[0,0]);launch=u>float(self.model.threshold)
        if launch:
            self.held=self.model.native(self.model.forecasts(h[:,-1]))[0]
            self.launch_tick=tick
        p=self.held.cpu().numpy().copy();ix=tick-self.launch_tick
        return p[ix].copy(),dict(start=bool(launch),age=ix,pre_age=age,utility=u,threshold=float(self.model.threshold),
            plan=p,proposal=p,state=h[0,-1].cpu().numpy().copy())
