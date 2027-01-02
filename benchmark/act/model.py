"""Upstream full ACT, optional causal full-width motion, and an actual stochastic latent law."""
from functools import lru_cache
import hashlib,math,copy,os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from lerobot.configs.types import FeatureType,PolicyFeature,NormalizationMode
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
D,K,Z,SIZE=512,100,32,256
OBS,ENV='observation.state','observation.environment_state'
CAM=('observation.images.exterior','observation.images.wrist')
SIGMA=.35
def upstream(device='cpu'):
    features={c:PolicyFeature(FeatureType.VISUAL,(3,SIZE,SIZE)) for c in CAM}
    features.update({OBS:PolicyFeature(FeatureType.STATE,(8,)),ENV:PolicyFeature(FeatureType.ENV,(D,))})
    cfg=ACTConfig(device=device,input_features=features,output_features={'action':PolicyFeature(FeatureType.ACTION,(7,))},
                  normalization_mapping={k:NormalizationMode.IDENTITY for k in ('VISUAL','STATE','ENV','ACTION')},
                  pretrained_backbone_weights=None,n_action_steps=10)
    assert (cfg.dim_model,cfg.n_heads,cfg.dim_feedforward,cfg.n_encoder_layers,cfg.n_vae_encoder_layers,cfg.n_decoder_layers,cfg.chunk_size,cfg.kl_weight)==(512,8,3200,4,4,1,100,10)
    return ACTPolicy(cfg)

class FeatureIdentity(nn.Module):
    def forward(self,x):return {'feature_map':x}

class Policy(nn.Module):
    def __init__(self,arm,device='cpu'):
        super().__init__();self.arm=arm;self.stock=upstream(device)
        self.vision=self.stock.model.backbone;self.stock.model.backbone=FeatureIdentity()
        self.view=nn.Parameter(torch.randn(2,D)*.01)
        self.relative=nn.Parameter(torch.randn(3,D)*.01)
        self.attention=nn.MultiheadAttention(D,8,batch_first=True)
        self.norm=nn.LayerNorm(D);self.feed=nn.Sequential(nn.Linear(D,1024),nn.GELU(),nn.Linear(1024,D));self.norm2=nn.LayerNorm(D)
        self.fuse=nn.Linear(D,D,bias=False);nn.init.zeros_(self.fuse.weight)
        self.prior=nn.Linear(D,Z);nn.init.zeros_(self.prior.weight);nn.init.zeros_(self.prior.bias)
        self.ref=nn.Sequential(nn.Linear(D+9,D),nn.GELU(),nn.Linear(D,D))
        self.route_attention=copy.deepcopy(self.attention);self.route_norm=copy.deepcopy(self.norm)
        self.route_feed=copy.deepcopy(self.feed);self.route_norm2=copy.deepcopy(self.norm2)
        self.route_relative=nn.Parameter(self.relative.detach().clone())
        self._latent=None
        def expose(_,inputs):
            return (self._latent,) if self._latent is not None else None
        self.stock.model.encoder_latent_input_proj.register_forward_pre_hook(expose)
        for k,n in [('qm',8),('qs',8),('am',7),('astd',7)]:
            self.register_buffer(k,torch.ones(n) if k in ('qs','astd') else torch.zeros(n))
    @property
    def geometric(self):return self.arm=='geometry_return'
    def encode(self,rgb):
        b,t=rgb.shape[:2];x=rgb.permute(0,1,2,5,3,4).reshape(-1,3,SIZE,SIZE).contiguous(memory_format=torch.channels_last).float()/127.5-1
        v=self.vision(x)['feature_map']
        return v.reshape(b,t,2,D,v.shape[-2],v.shape[-1])
    def body(self,features,q,goal):
        b,t=features.shape[:2];raw=features.permute(0,1,2,4,5,3).reshape(b,t,2,-1,D)
        cond=self.stock.model.encoder_robot_state_input_proj(q)+self.stock.model.encoder_env_state_input_proj(goal)[:,None]
        regions=(raw+self.view[None,None,:,None]).flatten(2,3)
        attn=(F.normalize(regions.float(),dim=-1)*F.normalize(cond.float(),dim=-1)[:,:,None]).sum(-1).mul(8).softmax(-1)
        return (cond+(attn.unsqueeze(-1)*regions).sum(2)).float()
    def states(self,body,route=False):
        b,t=body.shape[:2];assert t==5
        win=torch.stack([body[:,i:i+3] for i in range(3)],1).reshape(b*3,3,D)
        attn,norm,feed,norm2,relative=(self.route_attention,self.route_norm,self.route_feed,self.route_norm2,self.route_relative) if route else (self.attention,self.norm,self.feed,self.norm2,self.relative)
        inp=win+relative
        h=norm(win[:,-1]+attn(inp[:,-1:],inp,win,need_weights=False)[0][:,0])
        return norm2(h+feed(h)).reshape(b,3,D)
    def clock(self,p,due,age,left):
        u=p[:,1]-p[:,0];v=p[:,2]-p[:,1]
        direction=(F.normalize(v,dim=-1)-F.normalize(u,dim=-1))*((u.norm(dim=-1)>1e-6)&(v.norm(dim=-1)>1e-6))[:,None]
        ref=self.ref(torch.cat([p[:,1],due,age[:,None]/20,left[:,None]/6],-1))
        return (math.sqrt(D)*(direction*F.normalize(ref,dim=-1)).sum(-1)).clamp(-7,7).float()
    def input(self,v,q,g,p):
        return {OBS:q,ENV:(g+self.fuse(p[:,-1]) if self.geometric else g),CAM[0]:v[:,0],CAM[1]:v[:,1]}
    def imitate(self,rgb,q,g,actions,pad):
        v=self.encode(rgb)
        q=(q-self.qm)/self.qs
        p=self.states(self.body(v,q,g)) if self.geometric else None
        batch=self.input(v[:,-1],q[:,-1],g,p)
        batch.update(action=(actions-self.am)/self.astd,action_is_pad=pad)
        return self.stock(batch)
    def plan(self,v,q,g,p,z):
        b=self.input(v,q,g,p);b['observation.images']=[b[k] for k in CAM]
        self._latent=z
        try:y=self.stock.model(b)[0].float()*self.astd+self.am
        finally:self._latent=None
        return y
    def mean(self,body,states=None):
        return self.prior(states[:,-1] if self.geometric else F.layer_norm(body[:,-1],(D,))).float().tanh()
    def return_params(self):
        layers=[self.prior]
        if self.geometric:layers.extend([self.route_attention,self.route_norm,self.route_feed,self.route_norm2,self.ref])
        return [p for l in layers for p in l.parameters()]+([self.route_relative] if self.geometric else [])

@lru_cache(None)
def compositions(total,n):
    if n==0:return int(total==0)
    if total<n or total>20*n:return 0
    return sum(compositions(total-gap,n-1) for gap in range(1,21))
@lru_cache(None)
def feasible(phase,age,left):
    if not left:return 0,int(60-phase+age<=20)
    return (compositions(60-phase,left) if age<=20 else 0),sum(compositions(60-phase+age-g,left) for g in range(age+1,21))
def common_noise(seed,stage,number,kind):
    fit_seed=os.environ.get('ACT_FIT_SEED','11');prefix='act-full' if fit_seed=='11' else 'act-full/seed'+fit_seed
    bits=int.from_bytes(hashlib.sha256(f'{prefix}/{seed}/{stage}/{number}/{kind}'.encode()).digest()[:8],'little')
    rng=np.random.default_rng(bits)
    return rng.normal(size=Z).astype('f') if kind=='latent' else float(rng.random())

@lru_cache(None)
def episode_table(horizon=520):
    # Exact integers. Each column sums the preceding 1..100 positions of the last column.
    table=[[0]*(horizon+1) for _ in range(horizon//10+1)]
    table[0][0]=1
    for count in range(1,len(table)):
        previous=table[count-1];current=table[count];running=0
        for duration in range(1,horizon+1):
            running+=previous[duration-1]
            if duration>K:running-=previous[duration-K-1]
            current[duration]=running
    return table

def episode_compositions(duration,count):
    if duration<0 or duration<count or duration>K*count:return 0
    return episode_table()[count][duration]
@lru_cache(None)
def episode_feasible(horizon,tick,age,left):
    if not left:return 0,int(horizon-tick+age<=K)
    yes=episode_compositions(horizon-tick,left) if age<=K else 0
    wait=sum(episode_compositions(horizon-tick+age-g,left) for g in range(age+1,K+1))
    assert yes+wait>0
    return yes,wait
