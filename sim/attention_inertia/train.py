"""Matched frozen/joint INERTIA fits using real released pi05 proposal windows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from network import Camera, CameraTail, InertiaRefiner

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, value):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=2,allow_nan=False))
    tmp.replace(path)

def features(tail, x):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return tail(x.flatten(0,2).contiguous()).reshape(len(x),3,2,4,384)

class Windows:
    def __init__(self, root, source, camera, protocol):
        self.root=root
        paths=sorted(source.glob("*.npz"))
        if not paths:raise ValueError(f"No proposal windows under {source}")
        fields={k:[] for k in ("robot","plan","actions","task","episode","split","tick")}
        cache=root/"prefix";cache.mkdir(exist_ok=True)
        train_ids=set(protocol["source_public_ids"])
        expected=[]
        for path in paths:
            partition, task, episode=path.stem.split("_")
            if partition not in ("train","validation"):raise ValueError(path)
            with np.load(path) as z:
                n=len(z["plan"])
                for k in ("robot","plan","actions"):fields[k].append(z[k])
                task=int(task)
                split=(0 if partition=="train" else 1) if task in train_ids else 2
                for k,v in (("task",task),("episode",int(episode)),("split",split)):
                    fields[k].append(np.full(n,v,dtype=np.int64))
                fields["tick"].append(z["ticks"])
                # A completed cache entry contains all six views for each indexed window.
                dest=cache/(path.stem+".pt")
                if not dest.is_file():
                    images=torch.as_tensor(z["rgb"],device="cuda").flatten(0,2)
                    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                        h=camera.prefix(images).reshape(n,3,2,65,768).bfloat16().cpu()
                    tmp=dest.with_suffix(".part");torch.save(h,tmp);tmp.replace(dest)
                expected.append(dest)
        self.d={k:torch.as_tensor(np.concatenate(rows),device="cuda") for k,rows in fields.items()}
        self.hidden=torch.cat([torch.load(p,map_location="cpu",weights_only=True) for p in expected])
        self.splits=[torch.where(self.d["split"]==i)[0].cpu().numpy() for i in range(3)]
        if any(len(s)==0 for s in self.splits):raise ValueError("Empty partition")
        if len(set(self.d["episode"][self.splits[0]].cpu().tolist()) & set(self.d["episode"][self.splits[1]].cpu().tolist())):raise ValueError("Episode overlap")

    def batch(self, indices, tail):
        if tail is None:
            visual=self.fixed[indices]
        else:
            visual=features(tail,self.hidden[indices].cuda())
        d=self.d
        return (visual,d["task"][indices]),d["robot"][indices],d["plan"][indices],d["actions"][indices]

def words(root):
    with np.load(root/"text_clip.npz") as f:
        text=json.loads((root/"tasks.json").read_text())
        for i,sentence in enumerate(f["sentences"]):
            if str(sentence).strip().lower()!=text[str(i)].strip().lower():raise ValueError(f"Language misalignment at {i}")
        t=f["tokens"].astype("f");m=f["mask"]
        return torch.from_numpy((t*m[...,None]).sum(1)/m.sum(1)[:,None]).float()

def cost(y, target):
    arm=(y[...,:6]-target[...,:6]).abs().mean((1,2))
    jaw=((y[...,6]>0)!=(target[...,6]>0)).float().mean(1)
    return torch.stack((arm,jaw),-1).cpu().numpy()

@torch.no_grad()
def score(net,tail,windows,rows):
    raw=[];turns=[]
    for ss in range(0,len(rows),16):
        x,r,p,y=windows.batch(rows[ss:ss+16],tail)
        out,_,z=net(x,r,p)
        raw.append(np.stack([cost(p+a*(out[:,-1]-p),y) for a in [0,.25,.5,1]],1))
        unit=F.normalize(z[:,1:]-z[:,:-1],dim=-1)
        turns.append((unit[:,1]-unit[:,0]).cpu().numpy())
    return np.concatenate(raw),np.concatenate(turns)

def task_mean(a,task):
    return np.mean([a[task==t].mean(0) for t in np.unique(task)],0)

def fit(root,camera,ws,protocol,seed,joint,model_type=InertiaRefiner):
    mode="joint" if joint else "frozen"
    dest=root/"fit"/f"{mode}_{seed}";dest.parent.mkdir(exist_ok=True)
    if dest.with_suffix(".json").exists():return
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=model_type(words(root)).cuda()
    train,val,test=ws.splits
    q=ws.d["robot"][train]
    net.rm.copy_(q.mean(0));net.rs.copy_(q.std(0).clamp_min(.002))
    tail=CameraTail(camera).cuda() if joint else None
    if joint:
        tail.load_state_dict(torch.load(root/"tail_init.pt",weights_only=True,map_location="cuda"))
    cfg=protocol["fit"]
    groups=[dict(params=net.parameters(),lr=cfg["learning_rate"])]
    if joint:groups.append(dict(params=tail.parameters(),lr=cfg["inertia_lr"]))
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    scales=[0.,.25,.5,1.];trace=[];best=float("inf");grad={}
    val_tasks=ws.d["task"][val].cpu().numpy()
    for step in range(cfg["updates"]+1):
        if step%cfg["check_every"]==0:
            errors,_=score(net,tail,ws,val)
            means=task_mean(errors,val_tasks)
            criterion=means[:,0]+.15*means[:,1]
            scale_ix=int(np.argmin(criterion));val_loss=float(criterion[scale_ix])
            trace.append(dict(step=step,scores=means.tolist(),choice=scales[scale_ix]))
            if val_loss<best:
                best=val_loss;selected=step;alpha=scales[scale_ix]
                tmp=dest.with_suffix(".tmp")
                torch.save(dict(net=net.state_dict(),tail=tail.state_dict() if joint else None,alpha=alpha),tmp)
                tmp.replace(dest.with_suffix(".pt"))
        if step==cfg["updates"]:break
        indices=rng.choice(train,cfg["batch"],replace=False)
        x,r,p,y=ws.batch(indices,tail)
        pred,_,_=net(x,r,p)
        if step==0 and not torch.equal(pred[:,-1],p):raise ValueError("First forward changed stock")
        target=y[:,None].expand_as(pred)
        loss=F.smooth_l1_loss(pred[...,:6],target[...,:6],beta=.15)+.2*F.smooth_l1_loss(pred[...,6],target[...,6],beta=.3)
        opt.zero_grad();loss.backward()
        if step==1:
            items={"mixer":net.visual_mix.in_proj_weight,"language":net.language[1].weight}
            if joint:items["backbone"]=next(tail.block.parameters());items["cls"]=tail.cls[0].weight;items["grid"]=tail.grid.weight
            grad={k:float(v.grad.norm()) for k,v in items.items()}
            if not all(np.isfinite(v) and v>0 for v in grad.values()):raise RuntimeError(grad)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1)
        if joint:torch.nn.utils.clip_grad_norm_(tail.parameters(),1)
        opt.step()
    saved=torch.load(dest.with_suffix(".pt"),weights_only=True,map_location="cuda")
    net.load_state_dict(saved["net"])
    if joint:tail.load_state_dict(saved["tail"])
    with torch.no_grad():
        x,r,p,y=ws.batch(val[:4],tail)
        region,task=x
        _,base=net.observe(x)
        future=region.clone();future[:,-1]+=9
        _,perturbed=net.observe((future,task))
        leak=float((base[:,:2]-perturbed[:,:2]).abs().max())
        if leak>1e-5:raise RuntimeError(f"Future camera leak {leak}")
    errors,turn=score(net,tail,ws,test)
    test_task=ws.d["task"][test].cpu().numpy()
    means=task_mean(errors,test_task)
    spectra=np.linalg.eigvalsh(np.cov(turn.T)).clip(min=0)
    np.savez_compressed(dest.with_suffix(".npz"),errors=errors,turn=turn,task=test_task,episode=ws.d["episode"][test].cpu().numpy(),ticks=ws.d["tick"][test].cpu().numpy())
    result=dict(seed=seed,mode=mode,counts=list(map(len,ws.splits)),selected_update=selected,alpha=alpha,validation=trace,
                test=dict(stock=means[0].tolist(),deployed=means[scales.index(alpha)].tolist(),unscaled=means[-1].tolist(),tasks=len(set(test_task))),
                turn_participation_rank=float(spectra.sum()**2/(spectra**2).sum()),future_leak=leak,gradient=grad,checkpoint_sha256=digest(dest.with_suffix(".pt")))
    write_json(dest.with_suffix(".json"),result)
    print(mode,seed,result["test"],alpha,selected,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("source",type=Path);args=p.parse_args()
    root=args.root;protocol=json.loads((root/"protocol.json").read_text())
    torch.set_num_threads(2)
    camera=Camera(root).cuda().eval()
    ws=Windows(root,args.source,camera,protocol)
    initial=CameraTail(camera).cuda().eval()
    torch.save(initial.state_dict(),root/"tail_init.pt")
    with torch.no_grad():
        ws.fixed=torch.cat([features(initial,ws.hidden[i:i+16].cuda()) for i in range(0,len(ws.hidden),16)])
    print("cached",list(map(len,ws.splits)),ws.hidden.shape,flush=True)
    for seed in protocol["fit"]["seeds"]:
        for joint in (False,True):fit(root,camera,ws,protocol,seed,joint)
    write_json(root/"fits_complete.json",dict(models=6,protocol_sha256=digest(root/"protocol.json")))

if __name__=="__main__":main()
