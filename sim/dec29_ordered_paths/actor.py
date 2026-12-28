"""Full 64-channel ordered route representations and tickwise visuoproprioceptive control."""
import numpy as np
import torch
from torch import nn
from visual import raw,full

D=64
S=65
TRI=np.triu_indices(D,1)

def row_pca(x,w):return ((x/w['raw_scale'])@w['pca'])*w['pca_scale']

def linear(x,w):return np.column_stack([x,np.ones(len(x),'f')])@w

def normq(q,home):
    q=np.atleast_2d(q);x=(q-home)*np.array([25,25,25,1,1,1,35,35],'f');return np.clip(x,-6,6)

def staticq(home):
    home=np.atleast_2d(home);return home*np.array([2,2,2,.3,.3,.3,20,20],'f')

def phase(t):
    t=np.asarray(t,'f')[:,None];x=t/64
    return np.concatenate([x,np.sin(2*np.pi*x),np.cos(2*np.pi*x),np.sin(4*np.pi*x),np.cos(4*np.pi*x)],axis=1)

def fixed_ref(route):
    pts=np.array([0,16,32,48,64]);ts=np.arange(65);i=np.minimum(ts//16,3);a=((ts-pts[i])/16).astype('f')[:,None]
    return route[pts[i]]*(1-a)+route[pts[i+1]]*a

def geometry(route):
    # Level-two log signature of the complete geometric path, in all 64 choose 2 planes.
    z=route-route[0];a=z[:-1];b=z[1:]-a
    ij=(a[:,TRI[0]]*b[:,TRI[1]]-a[:,TRI[1]]*b[:,TRI[0]])*.5
    return np.vstack([np.zeros((1,len(TRI[0])),'f'),np.cumsum(ij,axis=0)])

def context(z,style):
    ticks=np.arange(64);direction='geometry' if style=='geometry' else 'direct'
    if direction=='geometry':
        a=geometry(z)
        return np.column_stack([np.broadcast_to(a[-1],(64,a.shape[1])),a[ticks+1]])
    full_idx=np.rint(np.linspace(0,64,32)).astype(int)
    pref_idx=np.rint(np.linspace(0,1,31)[None,:]*(ticks[:,None]+1)).astype(int)
    return np.column_stack([np.broadcast_to(z[full_idx].reshape(-1),(64,32*D)),z[pref_idx].reshape(64,31*D)])

def local(z,v,home):
    t=np.arange(64);at=lambda k:z[np.clip(t+k,0,64)];av=lambda k:v[np.clip(t+k,0,64)]
    return np.column_stack([at(0),at(3)-at(0),at(7)-at(0),at(-3)-at(0),av(0),av(2),av(5),av(10),av(-3),np.broadcast_to(staticq(home),(64,8)),phase(t)]).astype('f')

class RouteHead(nn.Module):
    def __init__(self,n_local):
        super().__init__()
        self.path=nn.Sequential(nn.Linear(4032,80),nn.LayerNorm(80),nn.GELU())
        self.local=nn.Sequential(nn.Linear(n_local,96),nn.LayerNorm(96),nn.GELU())
        self.fuse=nn.Sequential(nn.Linear(176,128),nn.GELU(),nn.Linear(128,7))
    def forward(self,path,state):return self.fuse(torch.cat([self.path(path),self.local(state)],-1))

class Actor:
    def __init__(self,root):
        from pathlib import Path
        root=Path(root)
        with np.load(root/'camera.npz')as f:self.w={k:f[k]for k in f.files}
        self.heads={}
        for m in ('fixed','direct','geometry'):
            ck=torch.load(root/(m+'.pt'),map_location='cpu',weights_only=True);self.heads[m]=RouteHead(int(ck['n_local']));self.heads[m].load_state_dict(ck['model']);self.heads[m].eval()
        self.gain=.30

    def visual(self,anchor,frames):
        x=full(anchor,frames);return row_pca(x,self.w),linear(np.clip(x/self.w['raw_scale'],-12,12),self.w['vis_coef'])

    @torch.inference_mode()
    def prepare(self,mode,home,frames,route_codes,other_codes):
        style='fixed' if mode=='fixed_direct' else 'direct' if mode in ('ordered_direct','direct_impulse') else 'geometry'
        z,v=route_codes;other=other_codes[0] if other_codes is not None else None
        if mode=='geometry_swapped':z,v=other_codes
        if mode=='geometry_endpoint':
            z=np.repeat(z[[-1]],S,axis=0);v=np.repeat(v[[-1]],S,axis=0)
        if mode=='geometry_scrambled':
            perm=np.r_[0,np.random.default_rng(2919).permutation(np.arange(1,64)),64];z=z[perm];v=v[perm]
        if style=='fixed':z=fixed_ref(z);v=fixed_ref(v)
        g=context(other if mode=='geometry_swapped_area' else z,style)
        h=local(z,v,home)
        w=self.w;g=np.clip((g-w[style+'_gm'])/w[style+'_gs'],-8,8)
        if mode=='geometry_zero_area':g=np.zeros_like(g)
        h=np.clip((h-w[style+'_lm'])/w[style+'_ls'],-8,8)
        pred=self.heads[style](torch.from_numpy(g).float(),torch.from_numpy(h).float()).numpy()
        self.plan=pred*w['yscale']+w['ymean'];self.home=home;self.anchor=frames[0];self.commands=np.zeros(3,'f');self.last=np.zeros(7,'f')
        self.previous_q=home.copy();self.previous_visual=np.zeros(4,'f')

    def step(self,t,frame,q):
        w=self.w
        obs=raw(self.anchor,frame)
        visual=linear(np.clip(obs/w['raw_scale'],-12,12),w['vis_coef'])[0]
        qp=normq(q,self.home);body=linear(np.column_stack([qp,qp*staticq(self.home),staticq(self.home),self.last[:3][None]]),w['body_coef'])[0]
        measured=.70*body[:3]+.20*self.commands+.10*visual[:3]
        # Read the full learned route state each tick; position is an auxiliary action-integral, not reference proprioception.
        cmd=np.zeros(7,'f');cmd[:3]=np.clip(self.plan[t,:3]+self.gain*(self.plan[t,3:6]-measured),-.85,.85);cmd[6]=1 if self.plan[t,6]>0 else -1
        return cmd

    def applied(self,action):
        self.commands+=action[:3];self.last=action.copy()
