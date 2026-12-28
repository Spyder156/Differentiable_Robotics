"""Episode-disjoint sampling of real asynchronous observations and aligned applied controls."""
import json
from pathlib import Path
import numpy as np
import torch
from motion import HISTORY,PATH,CELLS,DIM,CONTROL_HZ
from streams import write,digest


def robot(q):
    return torch.cat([q[...,:3],q[...,6:7]-q[...,7:8]],-1)


def from_numpy(a):
    return torch.as_tensor(a,device="cuda")


class Dataset:
    def __init__(self,root,with_forks=True):
        self.root=root
        compact=root/"source/compact"
        original=json.loads((compact/"design.json").read_text())["splits"]
        split=json.loads((root/"core/previous_split.json").read_text())
        train_tasks=set(split["source_ids"]);held=set(split["held_source_ids"])
        self.rows=[];self.groups={p:[] for p in ("train","calibration","familiar","unseen")}
        arrays={k:[] for k in ("raw","inertia","q","a")}
        self.start=[];self.length=[];self.events=[];base=0
        for part,entries in original.items():
            for r in entries:
                task=r["task"]
                tag="unseen" if part=="unseen" else "calibration" if task in held else "familiar" if part=="validation" else "train"
                if tag=="train":assert task in train_tasks
                pos=len(self.rows);self.groups[tag].append(pos);self.rows.append(r)
                with np.load(compact/"episodes"/r["file"]) as f:
                    for k in arrays:arrays[k].append(f[k])
                    n=len(f["a"]); signal=f["a"][:,-1]>=0
                    self.events.append(np.flatnonzero(signal[1:]!=signal[:-1])+1)
                if n<24:raise ValueError(r)
                self.start.append(base);self.length.append(n);base+=n
        self.a={k:from_numpy(np.concatenate(x)) for k,x in arrays.items()}
        self.start=np.array(self.start);self.length=np.array(self.length)
        self.by_task={p:{int(self.rows[i]["task"]):[] for i in idx} for p,idx in self.groups.items()}
        for p,idx in self.groups.items():
            for i in idx:self.by_task[p][self.rows[i]["task"]].append(i)
        rng=np.random.default_rng(871109)
        ids=rng.choice(self.groups["train"],8192)
        tt=self.start[ids]+np.array([rng.integers(2,n-9) for n in self.length[ids]])
        a=self.a["a"][tt];self.amu=a[:,:6].mean(0);self.asd=a[:,:6].std(0).clamp_min(.04)
        self.p_scale=from_numpy(np.array([.018,.018,.018,.025],np.float32))
        self.dscale=[]
        for dt in (1,2,4,8):
            dx=self.a["inertia"][tt+dt].float()-self.a["inertia"][tt].float()
            self.dscale.append(torch.stack([dx[:,0].square().mean().sqrt(),dx[:,1:].square().mean().sqrt()]).clamp_min(.004))
        self.dscale=torch.stack(self.dscale)
        self.dvec=torch.cat([self.dscale[:,0:1],self.dscale[:,1:2].expand(-1,16)],1)[:,:,None]
        if with_forks:self.load_forks()

    def load_forks(self):
        root=self.root
        info=json.loads((root/"forks/lock.json").read_text())
        self.fork_rows=info["source"]
        self.fork_groups={p:np.array([i for i,r in enumerate(self.fork_rows) if r["part"]==p])
                          for p in ("train","validation","same_task_validation","test")}
        hh=[];ee=[];hq=[];q=[];u=[];cmd=[];self.fork_full={}
        for i,r in enumerate(self.fork_rows):
            with np.load(root/"forks"/(r["key"]+".npz")) as f:
                ticks=f["ticks"].tolist();idx=[ticks.index(k) for k in (4,8)]
                hh.append(f["history"]);ee.append(f["endpoints"][:,: ,idx]);hq.append(f["history_q"]);q.append(f["q"]);u.append(f["prefix_u"]);cmd.append(f["commands"])
                if len(ticks)==8:self.fork_full[i]=f["endpoints"]
        self.fork={k:from_numpy(np.stack(val)) for k,val in dict(history=hh,end=ee,hq=hq,q=q,u=u,cmd=cmd).items()}

    def sample_indices(self,rng,group,batch,dense=False,enrich=False):
        tasks=sorted(self.by_task[group]);ts=rng.choice(tasks,batch);e=np.array([rng.choice(self.by_task[group][int(t)]) for t in ts])
        length=self.length[e]
        intervals=np.ones((batch,HISTORY-1),dtype=int) if dense else rng.choice([1,2,4,8],size=(batch,HISTORY-1),p=[.4,.25,.2,.15])
        for k in np.flatnonzero(intervals.sum(1)+10>=length):intervals[k]=1
        end=np.array([rng.integers(g.sum()+1,n-8) for g,n in zip(intervals,length)])
        if enrich:
            for k in range(batch//4):
                good=self.events[e[k]];good=good[(good>intervals[k].sum())&(good<length[k]-8)]
                if len(good):end[k]=rng.choice(good)
        t=end[:,None]-np.c_[np.flip(np.cumsum(np.flip(intervals,1),1),1),np.zeros(batch,dtype=int)]
        return e,t

    def batch(self,e,t):
        idx=self.start[e,None]+t;ii=from_numpy(idx);dt=np.diff(t,axis=1,prepend=t[:,:1])
        back=ii[:,:,None]-from_numpy(dt)[:,:,None]+torch.arange(PATH,device="cuda")
        mask=torch.arange(PATH,device="cuda")<from_numpy(dt)[:,:,None]
        path=self.a["a"][back.clamp(0,len(self.a["a"])-1)]*mask[...,None]
        end=ii[:,-1];future=torch.tensor([1,2,4,8],device="cuda")
        target=self.a["inertia"][end[:,None]+future].float()
        planned=self.a["a"][end[:,None]+torch.arange(PATH,device="cuda")]
        fm=(torch.arange(PATH,device="cuda")[None,:]<future[:,None])[None].expand(len(e),-1,-1)
        act=self.a["a"][end];prev=self.a["a"][end-1]
        event=torch.where((act[:,-1]>=0)!=(prev[:,-1]>=0),1+(act[:,-1]<0).long(),0)
        return dict(x=self.a["inertia"][ii].float(),semantic=self.a["raw"][end].float(),u=path,mask=mask,
                    sec=from_numpy((t-t[:,:1]).astype(np.float32))/CONTROL_HZ,
                    q=self.a["q"][end],future_q=self.a["q"][end[:,None]+future],fa=planned[:,None]*fm[...,None],
                    fm=fm,fdt=future[None].expand(len(e),-1)/CONTROL_HZ,target=target,action=act,event=event,
                    task=np.array([self.rows[i]["task"] for i in e]),episode=e,ticks=t)

    def fork_batch(self,indices,horizon=8,view=0,drop_end_action=True):
        f=self.fork;b=len(indices);K=7;j=(4,8).index(horizon);i=from_numpy(np.asarray(indices))
        hist=f["history"][i,view].float();end=f["end"][i,view,: ,j].float()
        cmd=f["cmd"][i].float();q=robot(f["q"][i,:,horizon-1])-robot(f["hq"][i,-1])[:,None]
        t=torch.tensor([0,4,8,12,12+horizon],device="cuda").float()[None].expand(b,-1)/CONTROL_HZ
        u=torch.zeros(b,5,PATH,7,device="cuda");u[:,1:4,:4]=f["u"][i].reshape(b,3,4,7)
        m=torch.zeros(b,5,PATH,device="cuda",dtype=torch.bool);m[:,1:4,:4]=True
        xx=torch.cat([hist[:,None].expand(-1,K,-1,-1,-1),end[:,:,None]],2)
        uu=u[:,None].expand(-1,K,-1,-1,-1).clone();mm=m[:,None].expand(-1,K,-1,-1).clone()
        fm=torch.arange(PATH,device="cuda")[None,None,:].expand(b,K,-1)<horizon
        plans=cmd[:,:,None,:]*fm[...,None]
        if not drop_end_action:uu[:,:,4]=plans;mm[:,:,4]=fm
        return dict(x=xx,u=uu,mask=mm,sec=t[:,None].expand(-1,K,-1),delta_q=q,fa=plans,fm=fm,
                    fdt=t.new_full((b,K),horizon/CONTROL_HZ),initial=hist[:,-1],end=end)

