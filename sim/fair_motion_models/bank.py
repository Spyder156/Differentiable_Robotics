"""Sample intact ordinary demonstrations and their actual previous native controls."""
from pathlib import Path
import numpy as np
import torch
from pixels import connect
from model import HISTORY,HORIZON

LANG=Path('/tmp/aktok_recovery_integration/inputs/text_clip.npz')
LENGTH=40


class Bank:
    def __init__(self):
        self.header,values=connect()
        self.pixels=torch.from_numpy(values[0])
        self.q=torch.from_numpy(values[1]).cuda();self.a=torch.from_numpy(values[2]).cuda()
        n=len(self.q);lo=np.zeros(n,'int64');hi=np.zeros(n,'int64');task=np.zeros(n,'int64')
        self.ok={};self.valid=[];counts={}
        for split in ('train','validation'):
            rows=[r for r in self.header['rows']if r['split']==split]
            good=[]
            for r in rows:
                i=r['begin'];j=i+r['length'];s=slice(i,j);lo[s]=i;hi[s]=j-1;task[s]=r['task']
                good.extend(range(i,j-LENGTH+1))
                if split=='validation':self.valid.append(r)
            self.ok[split]=torch.tensor(good,device='cuda')
            counts[split]=dict(episodes=len(rows),ticks=sum(r['length']for r in rows),eligible40=len(good),tasks=sorted({r['task']for r in rows}))
        self.counts=counts
        self.lo,self.hi,self.task=(torch.from_numpy(v).cuda()for v in (lo,hi,task))
        with np.load(LANG) as f:
            self.text=torch.from_numpy(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('f')).cuda()
        self.indices=torch.arange(1-HISTORY,LENGTH,device='cuda');self.horizon=torch.arange(HORIZON,device='cuda')
        end=counts['train']['ticks'];self.stats={k:(v[:end].mean(0),v[:end].std(0,unbiased=False).clamp_min(.001))for k,v in [('q',self.q),('a',self.a)]}

    def draw(self,split,batch,rng):
        idx=self.ok[split];return idx[torch.randint(len(idx),(batch,),device='cuda',generator=rng)]

    def previous(self,t):
        p=self.a[(t-1).maximum(self.lo[t])].clone()
        p[t==self.lo[t]]=0
        return p

    def rgb(self,t):
        flat=t.flatten().cpu()
        data=self.pixels.index_select(0,flat).cuda()
        return data.reshape(*t.shape,2,56,56,3)

    def batch(self,idx):
        t=(idx[:,None]+self.indices).maximum(self.lo[idx,None])
        image=self.rgb(t)
        future=(idx[:,None,None]+torch.arange(LENGTH,device='cuda')[None,:,None]+self.horizon).minimum(self.hi[idx,None,None])
        return (image[:,:,0],image[:,:,1],self.q[t],self.previous(t),self.text[self.task[idx]]),self.a[future]
