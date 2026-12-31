"""Time-aligned action history and fixed parental visual weights; never cross episode boundaries."""
import json
import numpy as np
import jax
import flax.nnx as nnx
from bank import Encoded
from attention_motor_internal import ROOT,P,D,H


class Source(Encoded):
    def __init__(self):
        super().__init__(json.loads((ROOT/'normalization.json').read_text()))
        self.rows=json.loads((ROOT/'roster.json').read_text());self.names={r['task_index']:r['task'] for r in map(json.loads,(ROOT/'public_tasks.jsonl').read_text().splitlines())}
        fields={k:[] for k in ('q','prev','targets','floor','high','task','eid','split','ids','mask')}
        self.ranges=[];start=0
        for r in self.rows:
            eid=r['id']
            with np.load(ROOT/'data'/f'ep{eid}.npz') as z:q=self.scaled(z['q'],'q');a=self.scaled(z['a'],'a')
            prev=np.roll(a,1,0);prev[0]=self.scaled(np.zeros(7,'f'),'a')
            tokens=[self.prompt(self.names[r['task']],p) for p in q]
            ids,valid=map(np.asarray,zip(*tokens));ids=ids.astype('int32');n=len(a)
            for name,item in zip(fields,(q,prev,a,np.full(n,start),np.full(n,start+n-1),np.full(n,r['task']),np.full(n,eid),np.full(n,r['split']),ids,valid)):fields[name].append(item)
            self.ranges.append((start,start+n,eid));start+=n
        for k,v in fields.items():setattr(self,k,np.concatenate(v))
        valid=(np.arange(start)%2==0)&(np.arange(start)-self.floor>=8)&(self.high-np.arange(start)>=9)
        self.sets={k:np.flatnonzero(valid&(self.split==k)) for k in ('train','validation','held')}
    def images(self,graph,theta,rest,seed):
        dest=ROOT/'feature_cache'/f'fp32_{seed}.npy';dest.parent.mkdir(exist_ok=True)
        if not dest.is_file():
            temp=dest.with_suffix('.part.npy');arr=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float32,shape=(len(self.q),2,16,D))
            run=jax.jit(lambda p,x:nnx.merge(graph,p,rest).spatial(x))
            for s,e,eid in self.ranges:
                with np.load(ROOT/'data'/f'ep{eid}.npz') as z:rgb=z['rgb']
                for offset in range(0,len(rgb),32):
                    batch=rgb[offset:offset+32];n=len(batch)
                    x=np.pad(batch,[(0,32-n)]+[(0,0)]*4,mode='edge');arr[s+offset:s+offset+n]=np.asarray(run(theta,x))[:n]
            arr.flush(); del arr;temp.replace(dest)
        self.cells=np.load(dest,mmap_mode='r')
    def get(self,ix):
        h=np.maximum(ix[:,None]+np.arange(-8,1,2),self.floor[ix,None])
        target=np.zeros((len(ix),H,32),'f');target[...,:7]=self.targets[ix[:,None]+np.arange(H)]
        return (self.cells[h],self.q[h],self.prev[h],self.ids[h],self.mask[h]),target
