"""Causal two-stream visual policies for raw, smoothed and innovative observations."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES=('raw','slow8','slow4','slow2','dual','innovation')
ALPHA={'slow8':.125,'slow4':.25,'slow2':.5}
SEEDS=(11,22,33)
THRESHOLDS=(.03,.05,.075,.10,.15,.20,.30,.40,.50,.60,.70,.80,.90)
def write(p,x):
    p=Path(p);tmp=p.with_suffix('.part');tmp.write_text(json.dumps(x,indent=1,allow_nan=False));tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while a:=f.read(1<<20):h.update(a)
    return h.hexdigest()
def ema(x,alpha):
    y=np.empty_like(x,dtype=np.float32);y[0]=x[0]
    for t in range(1,len(x)):y[t]=y[t-1]+alpha*(x[t]-y[t-1])
    return y

class Dataset:
    def __init__(self,root):
        r=root/'data';self.rows={};self.splits=json.loads((r/'design.json').read_text())['splits']
        ls={k:[] for k in ['raw','slow8','slow4','slow2','q','a','evt']};pos=0;vs=[];qs=[];aa=[]
        for part,rows in self.splits.items():
            for rec in rows:
                with np.load(r/'episodes'/rec['file']) as data:
                    x=data['inertia'].astype('float32').reshape(-1,544);q=data['q'].astype('float32');a=data['a'].astype('float32')
                if len(x)!=len(a) or len(x)<2:raise ValueError(rec)
                g=a[:,6]>=0;evt=np.zeros(len(a),dtype='int64');change=np.flatnonzero(g[1:]!=g[:-1])+1;evt[change]=np.where(g[change],1,2)
                self.rows[rec['id']]=dict(**rec,off=pos,n=len(a),events=change)
                ls['raw'].append(x.astype('float16'));ls['q'].append(q);ls['a'].append(a);ls['evt'].append(evt)
                for k,alpha in ALPHA.items():ls[k].append(ema(x,alpha).astype('float16'))
                if part=='train':vs.append(x[::6]);qs.append(q[::6]);aa.append(a[::6])
                pos+=len(a)
        self.arr={k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in ls.items()}
        self.stats={}
        for k,vals in [('v',vs),('q',qs),('a',aa)]:
            v=np.concatenate(vals);self.stats[k+'_mean']=torch.tensor(v.mean(0),device='cuda');self.stats[k+'_sd']=torch.tensor(v.std(0).clip(.01 if k=='q' else .05,None),device='cuda')
        with np.load(r/'text_clip.npz') as f:language=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
        self.lang=torch.tensor(language,device='cuda').float()
        src=[self.rows[r['id']] for r in self.splits['train']]
        self.source={k:[d for d in src if d['task']==k] for k in sorted({d['task'] for d in src})}
        self.eventful={k:[d for d in group if len(d['events'])] for k,group in self.source.items()}
        n=sum(d['n']-1 for d in src);events=sum(len(d['events']) for d in src)
        self.class_weight=torch.tensor([1,(n/max(events,1))**.5,(n/max(events,1))**.5],device='cuda')
    def batch(self,rng):
        keys=list(self.source);ek=[k for k,v in self.eventful.items() if v];idx=[];tasks=[]
        for j in range(32):
            hit=j%2==0;key=rng.choice(ek if hit else keys);group=(self.eventful if hit else self.source)[key];r=group[rng.integers(len(group))]
            if hit:center=int(rng.choice(r['events']))-int(rng.integers(32))
            else:center=int(rng.integers(max(1,r['n']-32+1)))
            center=int(np.clip(center,0,max(0,r['n']-32)));t=np.clip(np.arange(center-16,center+32),0,r['n']-1)
            idx.append(r['off']+t);tasks.append(key)
        return torch.tensor(np.stack(idx),device='cuda'),torch.tensor(tasks,device='cuda')
    def indices(self,rows):
        rr=[self.rows[r['id']] for r in rows];length=max(d['n'] for d in rr)
        local=np.stack([np.minimum(np.arange(length),d['n']-1) for d in rr])
        offsets=np.array([d['off'] for d in rr])[:,None]
        return torch.tensor(offsets+local,device='cuda'),torch.tensor(offsets,device='cuda'),torch.tensor([d['task'] for d in rr],device='cuda'),[d['n'] for d in rr]
    def input(self,idx,tasks,mode,lag=0,offset=None):
        ix=torch.maximum(idx-lag,offset) if lag else idx
        base=mode if mode in ALPHA else 'raw' if mode in ('raw','state') else 'slow4'
        a=self.arr[base][ix].float();s=self.stats;a=(a-s['v_mean'])/s['v_sd']
        if mode in ('innovation','dual'):
            x=(self.arr['raw'][ix].float()-s['v_mean'])/s['v_sd'];b=x-a if mode=='innovation' else x
        elif mode=='state':
            a=torch.zeros_like(a);b=a
        else:b=a
        q=(self.arr['q'][idx]-s['q_mean'])/s['q_sd']
        return a,b,q,self.lang[tasks]

class Policy(nn.Module):
    def __init__(self,proprio):
        super().__init__();self.proprio=proprio
        self.proj=nn.Linear(544,96,bias=False)
        self.gate=nn.Sequential(nn.Linear(192,96),nn.GELU(),nn.Linear(96,96),nn.Sigmoid())
        self.norm=nn.LayerNorm(96);self.lang=nn.Sequential(nn.Linear(512,32),nn.LayerNorm(32),nn.GELU())
        self.memory=nn.GRU(96+32+(8 if proprio else 0),96,batch_first=True)
        self.arm=nn.Linear(96,6);self.grip=nn.Linear(96,1);self.switch=nn.Linear(96,3)
    def forward(self,a,b,q,lang,initial=None):
        a,b=self.proj(a),self.proj(b)
        gain=self.gate(torch.cat([a,b],-1));v=self.norm(a+gain*b);l=self.lang(lang)[:,None].expand(-1,v.shape[1],-1)
        inputs=[v,l]
        if self.proprio:inputs.append(q)
        z,state=self.memory(torch.cat(inputs,-1),initial)
        return self.arm(z),self.grip(z).squeeze(-1),self.switch(z),gain.mean(-1),state

def losses(model,ds,idx,task,mode):
    arm,grip,switch,_,_=model(*ds.input(idx,task,mode))
    a=ds.arr['a'][idx][:,16:];event=ds.arr['evt'][idx][:,16:];arm=arm[:,16:];switch=switch[:,16:];grip=grip[:,16:]
    scaled=(a[...,:6]-ds.stats['a_mean'][:6])/ds.stats['a_sd'][:6]
    return F.smooth_l1_loss(arm,scaled)+.5*F.binary_cross_entropy_with_logits(grip,(a[...,6]>=0).float())+.8*F.cross_entropy(switch.reshape(-1,3),event.flatten(),weight=ds.class_weight)

