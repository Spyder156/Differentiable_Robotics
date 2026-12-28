"""Feature and annotation bank. Simulator measurements are used only to construct objective/evaluation labels."""
import collections,json,os
from pathlib import Path
import numpy as np
import torch
from observer import text_code
from losslabels import labels as native_loss_labels

R=Path(os.getenv("ACQUISITION_ROOT","/workspace/evidence"))
class Bank:
    def __init__(self,split,device,subset=None):
        self.device=device;self.rows=[];self.objects=[];feat=[]
        self.manifest=[json.loads(l) for l in (R/"manifest.jsonl").read_text().splitlines()]
        for row in self.manifest:
            if row["split"]!=split or (subset is not None and row["id"] not in subset):continue
            path=R/"features"/split/(row["id"]+".npz")
            if not path.exists():continue
            with np.load(path) as f:
                d={k:f[k] for k in ("z","q","prev","ticks","goal","objects","target","outcome","grasp","held","stable","ref_grasp","ref_lift","ref_close","decision")}
            d["native_lost"]=native_loss_labels(R/"data"/split/(row["id"]+".npz"),d["ticks"],R/"loss_labels"/split/(row["id"]+".npz"))
            self.rows.append(row);self.objects.append(d["objects"].tolist());feat.append(d)
        assert feat,(split,"no features")
        n=len(feat);T=max(len(d["q"]) for d in feat);O=max(len(d["objects"]) for d in feat);self.N=n;self.T=T
        assert T<=128
        sizes={"z":(n,T,2,17,96),"q":(n,T,8),"prev":(n,T,7),"ticks":(n,T),"goal":(n,512),"name":(n,O,64),"target":(n,),"outcome":(n,O),"grasp":(n,T,O),"held":(n,T,O),"lost":(n,T,O),"length":(n,),"nobj":(n,)}
        self.data={k:np.zeros(v,dtype=np.float16 if k=="z" else np.int64 if k in ("target","length","nobj","ticks") else np.float32) for k,v in sizes.items()}
        self.events={}
        for k in ("ref_close","ref_grasp","ref_lift","decision"):self.events[k]=np.asarray([int(d[k]) for d in feat])
        for i,d in enumerate(feat):
            T1=len(d["q"]);o=len(d["objects"]);hh=self.data
            for k in ("z","q","prev","ticks"):hh[k][i,:T1]=d[k]
            hh["ticks"][i,T1:]=9999;hh["length"][i]=T1;hh["nobj"][i]=o;hh["name"][i,:o]=np.stack([text_code(v) for v in self.objects[i]])
            hh["target"][i]=d["target"];hh["outcome"][i,:o]=d["outcome"];hh["grasp"][i,:T1,:o]=d["grasp"];hh["held"][i,:T1,:o]=d["held"]
            hh["lost"][i,:T1,:o]=d["native_lost"]
            hh["goal"][i]=d["goal"]/(np.linalg.norm(d["goal"])+1e-8)
        self.lengths=self.data["length"].copy();self.ticks=self.data["ticks"].copy();self.names=self.data["name"].copy();self.targets=self.data["target"].copy();self.nobj=self.data["nobj"].copy()
        self.outcomes=self.data["outcome"].copy();self.lookup={r["id"]:i for i,r in enumerate(self.rows)}
        self.data={k:torch.as_tensor(v,device=device) for k,v in self.data.items()}
        self.groups=collections.defaultdict(list)
        for i,r in enumerate(self.rows):self.groups[r["group"]].append(i)
        self.pairs=[]
        for group,ix in self.groups.items():
            yy=[bool(self.outcomes[i,self.targets[i]]) for i in ix]
            for a in range(len(ix)):
                for b in range(a):
                    if yy[a]!=yy[b]:self.pairs.append((ix[a],ix[b]))
    def index(self,ids,tick):
        return np.maximum((self.ticks[ids]<=np.asarray(tick)[:,None]).sum(1)-1,0)
    def time(self,ids,event,offset=0):
        actual=self.events[event][ids]+offset
        return self.index(ids,actual)
    def batch(self,ids,end,queries=None,intervention="normal",rng=None):
        ids=np.asarray(ids);idx=torch.as_tensor(ids,device=self.device);eb=torch.as_tensor(end,device=self.device)
        qo=self.targets[ids] if queries is None else np.asarray(queries);qo=torch.as_tensor(qo,device=self.device)
        anchor=torch.as_tensor(np.minimum(self.time(ids,"ref_close"),end),device=self.device)
        T=int(max(end))+1;d=self.data
        # Never materialize samples after this batch's last observable tick.
        z=d["z"][idx,:T].float();q=d["q"][idx,:T];prev=d["prev"][idx,:T];goal=d["goal"][idx];name=d["name"][idx,qo]
        if intervention=="zero_camera":z=torch.zeros_like(z)
        if intervention in ("shuffle_images","swap_wrist","swap_ext","blind_swap"):
            # Replace only cameras using the opposite outcome member of this *same command group* when available.
            pairs=[]
            for i in ids:
                group=self.groups[self.rows[i]["group"]]
                choices=[j for j in group if self.outcomes[j,self.targets[j]]!=self.outcomes[i,self.targets[i]] and self.lengths[j]>int(end[len(pairs)])]
                if not choices or intervention=="blind_swap":choices=[j for j in group if j!=i and self.lengths[j]>int(end[len(pairs)])]
                pairs.append(choices[0] if choices else i)
            donor=d["z"][torch.as_tensor(pairs,device=self.device),:T].float()
            if intervention in ("shuffle_images","blind_swap"):z=donor
            elif intervention=="swap_wrist":z=torch.stack([z[:,:,0],donor[:,:,1]],2)
            else:z=torch.stack([donor[:,:,0],z[:,:,1]],2)
        if intervention in ("reverse_camera","freeze_camera"):
            pos=torch.arange(T,device=self.device)[None].expand(len(idx),-1)
            sel=(eb[:,None]-pos).clamp(min=0) if intervention=="reverse_camera" else torch.zeros_like(pos)
            z=z[torch.arange(len(idx),device=self.device)[:,None],sel]
        if intervention=="shuffle_goal":
            other=[next(j for j in ((int(i)+p)%self.N for p in range(1,self.N)) if self.rows[j]["task_name"]!=self.rows[i]["task_name"]) for i in ids]
            di=torch.as_tensor(other,device=self.device);goal=d["goal"][di];name=d["name"][di,d["target"][di]]
        labels=torch.stack([d["outcome"][idx,qo],d["grasp"][idx,eb,qo],d["held"][idx,eb,qo],d["lost"][idx,eb,qo]],-1)
        return (z,q,prev,goal,name,eb,anchor),labels
