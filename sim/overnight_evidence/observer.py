"""Matched causal and observed-prefix attention readers over real exterior/wrist robot histories."""
import hashlib,re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SPECS={
 "causal_all":("causal","both","all",True),"prefix_all":("prefix","both","all",True),"last_all":("last","both","all",True),
 "causal_vision":("causal","both","none",True),"prefix_vision":("prefix","both","none",True),"last_vision":("last","both","none",True),
 "prefix_exterior":("prefix","exterior","none",True),"prefix_wrist":("prefix","wrist","none",True),"prefix_state":("prefix","none","all",True),
 "prefix_arm":("prefix","none","arm",True),"prefix_fingers":("prefix","none","fingers",True),"prefix_command":("prefix","none","commands",True),
 "prefix_nogoal":("prefix","both","all",False)}
def text_code(name,width=64):
    tokens=[x for x in re.findall(r"[a-z]+",str(name).lower()) if x]
    h=np.zeros(width,np.float32)
    for t in tokens:
        for z in [t]+["g"+t[i:i+3] for i in range(max(0,len(t)-2))]:
            s=hashlib.sha256(z.encode()).digest();h[int.from_bytes(s[:2],"big")%width]+=1 if s[2]&1 else -1
    return h/(np.linalg.norm(h)+1e-6)

class Observer(nn.Module):
    def __init__(self,mode,width=128):
        super().__init__();self.mode=mode;self.att,self.cam,self.state,self.use_goal=SPECS[mode];self.width=width
        self.goal=nn.Sequential(nn.Linear(576,width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,width))
        self.patch=nn.Linear(96,48);self.patch_goal=nn.Linear(width,48);self.patch_pos=nn.Parameter(torch.randn(2,17,48)*.025)
        self.sensor=nn.Sequential(nn.Linear(2*(48*2)+23+width,width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,width))
        self.pe=nn.Embedding(128,width)
        layer=nn.TransformerEncoderLayer(width,4,3*width,dropout=.09,activation="gelu",batch_first=True,norm_first=True)
        self.mix=nn.TransformerEncoder(layer,3,enable_nested_tensor=False);self.ln=nn.LayerNorm(width)
        self.out=nn.Linear(width,4)
        self.register_buffer("q_mean",torch.zeros(8));self.register_buffer("q_std",torch.ones(8))
    def forward(self,z,q,prev,goal,name,end,anchor,keep=False):
        B,T=q.shape[:2];dev=q.device;ids=torch.arange(T,device=dev);idx=torch.arange(B,device=dev)
        # Features and rewards beyond 'end' cannot participate as keys. Mask before differencing and attention.
        active=ids[None,:]<=end[:,None]
        ctx=self.goal(torch.cat([goal,name],-1)) if self.use_goal else torch.zeros(B,self.width,device=dev,dtype=q.dtype)
        if self.cam!="none":
            p=self.patch(z)+self.patch_pos[None,None];key=self.patch_goal(ctx)[:,None,None,None,:]
            # CLS contributes a global summary; target/instance binding also uses the entire spatial 4x4 grid.
            weights=torch.softmax((p[:,:,:,1:]*key).sum(-1)/np.sqrt(p.shape[-1]),dim=-1)
            viz=torch.cat([p[:,:,:,0],(p[:,:,:,1:]*weights[...,None]).sum(3)],dim=-1)
            if self.cam=="exterior":viz=torch.cat([viz[:,:,:1],torch.zeros_like(viz[:,:,1:])],2)
            if self.cam=="wrist":viz=torch.cat([torch.zeros_like(viz[:,:,:1]),viz[:,:,1:]],2)
            viz=viz.flatten(2)
        else:viz=q.new_zeros(B,T,192)
        q=(q-self.q_mean)/self.q_std
        useq=q
        if self.state in ("none","commands"):useq=torch.zeros_like(q)
        if self.state=="arm":useq=torch.cat([q[:,:,:6],torch.zeros_like(q[:,:,6:])],-1)
        if self.state=="fingers":useq=torch.cat([torch.zeros_like(q[:,:,:6]),q[:,:,6:]],-1)
        delta=useq-torch.cat([useq[:,:1],useq[:,:-1]],1)
        if self.att=="last":delta=torch.zeros_like(delta)
        u=prev if self.state in ("all","arm","commands") else torch.zeros_like(prev)
        x=self.sensor(torch.cat([viz,useq,delta,u,ctx[:,None].expand(-1,T,-1)],-1))+self.pe(ids)[None]
        x=x.masked_fill(~active[:,:,None],0)
        if self.att=="last":
            # Same transformer weights/depth on a singleton per query, removing cross-frame evidence.
            query=torch.stack([x[idx,end],x[idx,anchor]],1)
            h=self.ln(self.mix(query.reshape(B*2,1,-1)).reshape(B,2,-1));last=h[:,0];old=h[:,1]
        else:
            mask=torch.ones(T,T,device=dev,dtype=torch.bool).triu(1) if self.att=="causal" else None
            h=self.ln(self.mix(x,mask=mask,src_key_padding_mask=~active));last=h[idx,end];old=h[idx,anchor]
        now=self.out(last);earlier=self.out(old)
        return (now,earlier,last,old) if keep else (now,earlier)
