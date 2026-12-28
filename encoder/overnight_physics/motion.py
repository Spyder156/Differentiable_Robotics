"""Causal, regional visual encoders with explicit elapsed time and past-control support."""
from collections import deque

import torch
from torch import nn
from torch.nn import functional as F

CELLS, DIM, HIDDEN, HISTORY, PATH = 17,32,64,5,8
CONTROL_HZ = 20.0
METHODS = ("original","attention","attention_physical","displacement","observer")


def mlp(n, h, m):
    return nn.Sequential(nn.Linear(n,h), nn.GELU(), nn.Linear(h,m))


def time_features(seconds):
    ticks = (seconds*CONTROL_HZ).clamp(0,64)
    return torch.stack([ticks/8,torch.log1p(ticks)/2,torch.sin(ticks/4),torch.cos(ticks/4)],-1)


class ControlPath(nn.Module):
    """An ordered quadrature over the actions actually applied between images."""
    def __init__(self):
        super().__init__()
        self.map = mlp(7*5+5,48,32)

    def forward(self,u,mask,seconds):
        m=mask.float();length=m.sum(-1);norm=length.clamp_min(1)
        phase=(m.cumsum(-1)-.5)/norm[...,None]
        weights=torch.stack([m,m*(2*phase-1),m*torch.cos(phase*torch.pi*2),
                             m*torch.sin(phase*torch.pi*2),m*(phase>=.5)],-2)/norm[...,None,None]
        pool=(weights@u).flatten(-2)
        return self.map(torch.cat([pool,time_features(seconds),(length>0).float().unsqueeze(-1)],-1))


class Motion(nn.Module):
    def __init__(self,method):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        self.method=method
        if method=="original":
            return
        self.lift=nn.Linear(DIM,HIDDEN)
        self.locations=nn.Parameter(torch.randn(CELLS,HIDDEN)*.02)
        self.spatial=nn.TransformerEncoderLayer(HIDDEN,4,HIDDEN*2,dropout=0,batch_first=True,
                                               norm_first=True,activation="gelu")
        self.path=ControlPath()
        self.read=mlp(HIDDEN*2,HIDDEN,DIM)
        if method.startswith("attention"):
            self.input_time=mlp(36,HIDDEN,HIDDEN)
            self.temporal=nn.TransformerEncoderLayer(HIDDEN,4,HIDDEN*2,dropout=0,batch_first=True,
                                                     norm_first=True,activation="gelu")
        elif method=="displacement":
            self.delta=mlp(HIDDEN*2+36,96,HIDDEN)
            self.rate=mlp(HIDDEN+4,48,1)
        else:
            self.acceleration=mlp(HIDDEN*2+36,96,HIDDEN)
            self.gains=mlp(HIDDEN*2+36,96,HIDDEN*2)
            self.mix=mlp(HIDDEN*2,HIDDEN,HIDDEN)

    def forward(self,x,u,mask,seconds):
        """x[B,T,17,32], preceding u[B,T,8,7], bool mask[B,T,8], timestamps[B,T] seconds."""
        if self.method=="original":
            return x
        b,t,n,_=x.shape
        dt=torch.cat([torch.zeros_like(seconds[:,:1]),seconds[:,1:]-seconds[:,:-1]],1)
        control=self.path(u,mask,dt)
        h=self.spatial((self.lift(x)+self.locations).reshape(b*t,n,HIDDEN)).reshape(b,t,n,HIDDEN)
        if self.method.startswith("attention"):
            time=self.input_time(torch.cat([control,time_features(seconds-seconds[:,:1])],-1))
            data=(h+time[:,:,None]).transpose(1,2).reshape(b*n,t,HIDDEN)
            causal=torch.ones(t,t,device=x.device,dtype=torch.bool).triu(1)
            motion=self.temporal(data,src_mask=causal).reshape(b,n,t,HIDDEN).transpose(1,2)
        elif self.method=="displacement":
            displacements=[];importance=[]
            for lag in (1,2,4):
                earlier=(torch.arange(t,device=x.device)-lag).clamp_min(0)
                span=(seconds-seconds[:,earlier]).clamp_min(0)
                delta=h-h[:,earlier]
                duration=(span*CONTROL_HZ).clamp_min(1)[:,:,None,None]
                # Accumulate signed motion and commands over the actual time covered by this pair.
                integrated=(control*dt[:,:,None]).cumsum(1)
                segment=(integrated-integrated[:,earlier])/span.clamp_min(1/CONTROL_HZ)[:,:,None]
                tf=time_features(span)[:,:,None].expand(-1,-1,n,-1)
                branch=self.delta(torch.cat([delta,delta/duration.sqrt(),segment[:,:,None].expand(-1,-1,n,-1),tf],-1))
                displacements.append(branch)
                importance.append(self.rate(torch.cat([h,tf],-1)))
            weights=torch.softmax(torch.stack(importance,-1),-1)
            motion=(torch.stack(displacements,-1)*weights).sum(-1)
        else:
            pos=h[:,0];velocity=torch.zeros_like(pos);series=[]
            for i in range(t):
                if i:
                    elapsed=(dt[:,i]*CONTROL_HZ/4).clamp(.01,4)[:,None,None]
                    drive=torch.cat([control[:,i],time_features(dt[:,i])],-1)[:,None].expand(-1,n,-1)
                    acc=.3*torch.tanh(self.acceleration(torch.cat([pos,velocity,drive],-1)))
                    forecast=pos+elapsed*velocity+.5*elapsed.square()*acc
                    predicted_v=velocity+elapsed*acc
                    innovation=h[:,i]-forecast
                    gains=self.gains(torch.cat([h[:,i],innovation,drive],-1)).sigmoid()
                    kp,kv=gains.chunk(2,-1)
                    pos=forecast+kp*innovation
                    velocity=predicted_v+kv*innovation/elapsed
                series.append(self.mix(torch.cat([pos,velocity],-1)))
            motion=torch.stack(series,1)
        return x+.4*self.read(torch.cat([h,motion],-1))


class Heads(nn.Module):
    """The future-control path exists only here, after the causal state is computed."""
    def __init__(self):
        super().__init__()
        self.path=ControlPath()
        self.spatial_key=mlp(DIM,48,1)
        self.context=mlp(DIM*2,96,80)
        self.next_image=mlp(DIM+80+36,128,DIM)
        self.semantic=mlp(DIM,80,DIM)
        self.action=mlp(80,96,7)
        self.event=mlp(80,64,3)
        self.motion=mlp(80+36,96,4)
        self.observed=mlp(DIM*4,96,4)
        self.decoder=mlp(DIM,64,DIM)

    def pool(self,z):
        patch=z[...,1:,:]
        return torch.cat([z[...,0,:],(patch*self.spatial_key(patch).softmax(-2)).sum(-2)],-1)

    def current(self,z):
        c=self.context(self.pool(z))
        return self.action(c),self.event(c)

    def future(self,z,u,mask,dt):
        # u [...,K,8,7] contains proposed commands for K alternative horizons/plans.
        K=u.shape[-3];ctx=self.context(self.pool(z))
        ctl=torch.cat([self.path(u,mask,dt),time_features(dt)],-1)
        c=torch.cat([ctx.unsqueeze(-2).expand(*ctl.shape[:-1],80),ctl],-1)
        spatial=z.unsqueeze(-3).expand(*z.shape[:-2],K,CELLS,DIM)
        dz=self.next_image(torch.cat([spatial,c.unsqueeze(-2).expand(*c.shape[:-1],CELLS,c.shape[-1])],-1))
        return dz,self.motion(c)

    def measured(self,x,y):
        return self.observed(torch.cat([self.pool(y)-self.pool(x), self.pool(x)],-1))


class Stream:
    """One independent history per physical camera. Timestamps are measured in seconds."""
    def __init__(self,motion):
        self.model=motion.eval()
        self.rows=deque(maxlen=HISTORY)

    @classmethod
    def load(cls,path,device="cuda"):
        ck=torch.load(path,map_location=device,weights_only=True)
        model=Motion(ck["method"]).to(device)
        model.load_state_dict(ck["motion"])
        return cls(model)

    def reset(self):
        self.rows.clear()

    @torch.inference_mode()
    def update(self,cells,timestamp,previous_actions=None):
        device=next(self.model.parameters(),torch.empty(0,device=cells.device if isinstance(cells,torch.Tensor) else "cpu")).device
        x=torch.as_tensor(cells,dtype=torch.float32,device=device).reshape(CELLS,DIM)
        if self.rows and timestamp<=self.rows[-1][3]:
            raise ValueError("timestamps must increase within a physical stream")
        u=x.new_zeros(PATH,7);m=torch.zeros(PATH,dtype=torch.bool,device=device)
        if previous_actions is not None:
            actions=torch.as_tensor(previous_actions,dtype=torch.float32,device=device).reshape(-1,7)
            if len(actions)>PATH:
                raise ValueError("More than eight control ticks elapsed; provide intermediate observations or reset.")
            u[:len(actions)]=actions;m[:len(actions)]=True
        self.rows.append((x,u,m,float(timestamp)))
        xx,uu,mm,ts=zip(*self.rows)
        masks=torch.stack(mm);masks[0]=False
        return self.model(torch.stack(xx)[None],torch.stack(uu)[None],masks[None],x.new_tensor(ts)[None])[0,-1]
