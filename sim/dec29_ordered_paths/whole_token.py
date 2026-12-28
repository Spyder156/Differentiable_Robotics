"""A whole prerecorded route becomes exactly one fixed 96D motor token."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from actor import Actor,linear,normq,staticq

DIM=2432
TICKS=64
TOKEN=96
UP=np.triu_indices(68,1)
SPATIAL=(UP[0]<64)&(UP[1]<64)
TIME=(UP[0]<64)&(UP[1]>=64)

def descriptor(z,kind):
    e=z[-1]-z[0];m=z.mean(0)
    if kind=='direct':
        core=z[np.rint(np.linspace(0,64,36)).astype(int)].flatten()
    elif kind=='static':
        centered=z-z.mean(0);core=(centered.T@centered/len(z))[np.triu_indices(64)]
    else:
        phase=np.linspace(0,2*np.pi,65);clock=np.column_stack([np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)]).astype('f')
        extended=np.column_stack([z,clock]);delta=extended-extended[0];cross=delta[:-1].T@np.diff(delta,axis=0)
        core=((cross-cross.T)*.5)[UP]
    x=np.r_[core,e,m];return np.pad(x,(0,DIM-len(x))).astype('f')

class Encoder(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(DIM,144),nn.LayerNorm(144),nn.GELU(),nn.Dropout(.08),nn.Linear(144,TOKEN))
    def forward(self,x):return self.net(x)

class TokenActor(Actor):
    def __init__(self,root):
        self.root=Path(root)
        with np.load(self.root.parent/'camera.npz')as f:self.w={k:f[k]for k in f.files}
        with np.load(self.root/'codec.npz')as f:self.codec={k:f[k]for k in f.files}
        self.enc={}
        for mode in ('direct','geometry','static'):
            ck=torch.load(self.root/(mode+'.pt'),map_location='cpu',weights_only=True);net=Encoder().eval();net.load_state_dict(ck);self.enc[mode]=net
        self.gain=.3

    @torch.inference_mode()
    def tokenize(self,mode,z,other=None):
        kind='direct' if mode.startswith('direct') else 'static' if mode=='static_token' else 'geometry'
        if mode.endswith('_swapped'):z=other
        if mode=='geometry_token_erased':
            order=np.r_[0,np.random.default_rng(2919).permutation(np.arange(1,64)),64];z=z[order]
        f=self.codec;d=descriptor(z,kind);x=np.clip((d-f[kind+'_mean'])/f[kind+'_scale'],-8,8)
        if mode=='geometry_token_zero_spatial':x[np.flatnonzero(SPATIAL)]=0.
        if mode=='geometry_token_zero_time':x[np.flatnonzero(TIME)]=0.
        return self.enc[kind](torch.from_numpy(x)[None])[0].numpy().copy()

    def code_from_teacher(self,act):
        c=np.vstack([np.zeros(3,'f'),np.cumsum(act[:-1,:3],axis=0)])
        y=np.column_stack([act[:,:3],c,act[:,6]])
        x=((y-self.w['ymean'])/self.w['yscale']).reshape(-1)
        return ((x-self.codec['plan_center'])@self.codec['plan_basis'].T)/self.codec['token_scale']

    def motor_reset(self,token,initial_image,home):
        # The only goal-specific datum retained below is the fixed 96-dimensional token.
        self.token=np.asarray(token,'f').copy();assert self.token.shape==(TOKEN,)
        self.anchor=np.asarray(initial_image);self.home=home.copy();self.last=np.zeros(7,'f');self.commands=np.zeros(3,'f')

    def step(self,t,frame,q):
        f=self.codec;basis=f['plan_basis'].reshape(TOKEN,TICKS,7)[:,t];base=f['plan_center'].reshape(TICKS,7)[t]
        y=((self.token*f['token_scale'])@basis+base)*self.w['yscale']+self.w['ymean']
        # Single-token decoder uses the sensed current state and own past actuations, never a reference frame at t.
        from visual import raw
        obs=raw(self.anchor,frame);vi=linear(np.clip(obs/self.w['raw_scale'],-12,12),self.w['vis_coef'])[0]
        qp=normq(q,self.home);body=linear(np.column_stack([qp,qp*staticq(self.home),staticq(self.home),self.last[:3][None]]),self.w['body_coef'])[0]
        estimate=.70*body[:3]+.20*self.commands+.10*vi[:3];u=np.zeros(7,'f')
        u[:3]=np.clip(y[:3]+self.gain*(y[3:6]-estimate),-.85,.85);u[6]=1 if y[6]>0 else -1
        return u
