"""A fixed-ten feedback motor with separate spatial and causal temporal paths."""
import torch
from torch import nn
from torch.nn import functional as F


class Policy(nn.Module):
    def __init__(self,mode,zwidth):
        super().__init__();self.mode=mode;self.zwidth=zwidth
        self.patch=nn.Linear(32,48);self.pos=nn.Parameter(torch.randn(17,48)*.02)
        self.task=nn.Linear(512,48);self.robot=nn.Linear(15,48)
        self.read=nn.Linear(48,48);self.write=nn.Linear(48,48)
        self.spatial=nn.Linear(48*2,zwidth)
        self.temporal=nn.GRU(zwidth+96,96,batch_first=True)
        self.plan=nn.Sequential(nn.Linear(96+zwidth,96),nn.GELU(),nn.Linear(96,zwidth))
        self.motor=nn.Sequential(nn.Linear(96+2*zwidth+48+1,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,7))

    def regions(self,x):
        return x[:,:,1:].reshape(*x.shape[:2],2,2,2,2,48).mean((3,5)).flatten(2,3)

    def spatial_state(self,x,language,previous,bank):
        h=self.patch(x)+self.pos
        if self.mode=='pooled':
            # Same output width and motion-memory parameters; exclude regional layout.
            h=torch.cat([h[:,:,:1],h[:,:,1:].mean(2,keepdim=True).expand_as(h[:,:,1:])],2)
        motion=self.patch(x)-self.patch(previous)
        if self.mode=='transfer':
            q=self.read(motion+language[:,:,None]);attn=(q@bank.transpose(-2,-1)/48**.5).softmax(-1)
            h=h+self.write(attn@bank)
        score=(self.read(h)*language[:,:,None]).sum(-1)/48**.5
        pooled=(h*score.softmax(2).unsqueeze(-1)).sum(2)
        return self.spatial(torch.cat([h[:,:,0],pooled],-1))

    def decode(self,h,s,d,robot,age):
        return self.motor(torch.cat((h,s,d-s,robot,age),-1))

    def forward(self,x,q,prev,txt):
        b,t=x.shape[:2];assert t%10==0
        language=self.task(txt)[:,None].expand(-1,t,-1);robot=self.robot(torch.cat((q,prev),-1))
        region=self.regions(self.patch(x)+self.pos).reshape(b,t//10,10,4,48).mean(2)
        bank=F.pad(region[:,:-1],(0,0,0,0,1,0)).repeat_interleave(10,1)
        s=self.spatial_state(x,language,torch.cat((x[:,:1],x[:,:-1]),1),bank)
        h=self.temporal(torch.cat((s,robot,language),-1))[0]
        dst=self.plan(torch.cat((h[:,::10],s[:,::10]),-1))
        age=(torch.arange(t,device=x.device)%10/9).view(1,t,1).expand(b,-1,-1)
        return self.decode(h,s,dst.repeat_interleave(10,1),robot,age),dst,s[:,9::10]

    def step(self,x,q,prev,txt,state):
        # Single camera measurement and native measured state, before the motor command.
        b=len(x);language=self.task(txt)[:,None];robot=self.robot(torch.cat((q,prev),-1))[:,None]
        if state is None:
            age=0;last=x;bank=x.new_zeros(b,1,4,48);total=torch.zeros_like(bank);mem=None;dest=None
        else:age,last,bank,total,mem,dest=state
        s=self.spatial_state(x[:,None],language,last[:,None],bank)
        h,mem=self.temporal(torch.cat((s,robot,language),-1),mem)
        if age==0:dest=self.plan(torch.cat((h,s),-1))
        a=self.decode(h,s,dest,robot,x.new_full((b,1,1),age/9))[:,0]
        total=total+self.regions(self.patch(x[:,None])+self.pos)
        if age==9:bank=total/10;total=torch.zeros_like(total)
        return a,((age+1)%10,x,bank,total,mem,dest)

