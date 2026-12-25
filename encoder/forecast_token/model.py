"""Predict a latent trajectory whose selected endpoint specifies the token and its duration."""
from copy import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from anchor import D, components, next_move


HORIZONS = (6, 10, 14)
KNOTS = (0, 4, 8, 12, 16, 20)


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(D+23,80),nn.LayerNorm(80),nn.GELU())
        self.gru=nn.GRU(80,64,batch_first=True)
        self.context=nn.Sequential(nn.Linear(64+D,96),nn.LayerNorm(96),nn.GELU())
        self.coeff=nn.Linear(96,5*40)
        self.basis=nn.Parameter(torch.empty(40,D));nn.init.normal_(self.basis,std=.04)
        self.free=nn.Linear(96,3)
        self.speed=nn.Parameter(torch.zeros(5))

    def encode(self,z,q,a,hidden=None,qprev=None):
        scale=q.new_tensor([4,4,4,.32,.32,.32,24,24])
        dscale=q.new_tensor([50,50,50,5,5,5,100,100])
        prior=torch.cat([q[:,:1],q[:,:-1]],1) if qprev is None else qprev
        x=torch.cat([z,q*scale,((q-prior)*dscale).clamp(-8,8),a],-1)
        return self.gru(self.encoder(x),hidden)

    def forecast(self,h,base):
        features=self.context(torch.cat([h,base],-1))
        residual=(self.coeff(features).reshape(-1,5,40).tanh()@self.basis)
        time=base.new_tensor(KNOTS[1:])/10
        coeff=time*(1+.25*self.speed.tanh())
        knots=base[:,None]*coeff[None,:,None]+residual
        knots=torch.cat([torch.zeros_like(knots[:,:1]),knots],1)
        t=torch.arange(21,device=base.device)
        low=(t//4).clamp(max=4);alpha=((t-4*low)/4)[None,:,None]
        path=knots[:,low]*(1-alpha)+knots[:,low+1]*alpha
        return path,features

    def scores(self,path,context,mode):
        if mode=='free':
            return self.free(context)
        t=torch.tensor(HORIZONS,device=path.device)
        v=path[:,t]-path[:,t-4];w=path[:,t+4]-path[:,t]
        return 8*(1-nn.functional.cosine_similarity(v,w,dim=-1,eps=1.e-6))


class ForecastController:
    def __init__(self,file,device='cuda',schedule='learned',content='matched'):
        ck=torch.load(file,map_location=device,weights_only=True)
        self.device=device;self.pol,self.dec=components(device);self.net=Forecast().to(device).eval()
        self.net.load_state_dict(ck['model']);self.mode=ck['mode']
        self.schedule=schedule;self.content=content
        if schedule not in ('learned','alternating','fixed') or content not in ('matched','ten'):raise ValueError('Unknown intervention')
        self.reset(0)

    def fork(self):
        other=copy(self);other.reset(self.task);return other

    def reset(self,task,seed=None):
        self.task=task;self.t=0;self.next=0;self.memory=[];self.chunk=[];self.local=[]
        self.move=self.scene=self.hidden=self.prev_q=None;self.second=10

    @torch.inference_mode()
    def step(self,z,q,previous):
        q=torch.as_tensor(q,device=self.device,dtype=torch.float32).reshape(1,1,8)
        a=torch.as_tensor(previous,device=self.device,dtype=torch.float32).reshape(1,1,7)
        h,self.hidden=self.net.encode(z.reshape(1,1,-1),q,a,self.hidden,self.prev_q)
        self.prev_q=q;self.local=[h[0,0]]
        start=self.t==self.next;score=0.
        if start:
            if self.chunk:self.memory.append(torch.cat([self.chunk[0],self.move]))
            self.scene=z if self.scene is None else self.scene
            base=next_move(self.pol,self.scene,self.memory)
            path,context=self.net.forecast(h[0],base[None])
            if self.t%20==0:
                logits=self.net.scores(path,context,self.mode)[0]
                duration=10 if self.mode=='fixed' else HORIZONS[int(logits.argmax())]
                if self.schedule=='alternating':duration=6 if self.t%40==0 else 14
                if self.schedule=='fixed':duration=10
                self.second=20-duration;score=float(logits.max())
            else:
                duration=self.second
            self.move=path[0,duration if self.content=='matched' else 10];self.next=self.t+duration;self.chunk=[]
        self.chunk.append(z);self.t+=1
        obs=torch.stack(self.chunk)[None];dest=self.chunk[0]+self.move
        pad=torch.zeros(obs.shape[:2],dtype=torch.bool,device=self.device)
        a=self.dec(obs,dest[None],self.chunk[0][None],pad)[0,-1]
        return a,dict(start=start,age=len(self.chunk)-1,score=score,destination=dest,move=self.move)
