"""Train identical-size full-expert projection adapters on the recorded flow targets."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from adapter import Adapter
from cache import ROOT,sources

def write_json(path,value):
    tmp=path.with_suffix(".part");tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)

def read_words():
    with np.load(ROOT/"text_clip.npz") as f:
        x=f["tokens"].astype("f");mask=f["mask"]
        return torch.from_numpy((x*mask[...,None]).sum(1)/mask.sum(1)[:,None]).float()

def bank():
    data={k:[] for k in ("visual","sensor","task","hidden","base","target","split")}
    for path in sources():
        with np.load(path) as p,np.load(ROOT/"vision"/path.name) as v,np.load(ROOT/"flow_cache"/path.name) as f:
            n=len(p["ticks"])
            data["visual"].append(v["visual"])
            data["sensor"].append(np.concatenate((p["q"],p["previous"]),axis=-1))
            data["task"].append(np.full(n,int(p["task"]),dtype=np.int64))
            data["split"].append(np.full(n,0 if path.name.startswith("train_") else 1))
            for k in ("hidden","base","target"):data[k].append(f[k])
    return {k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in data.items()}

def error(m,d,ii):
    delta=m(d["visual"][ii],d["sensor"][ii],d["task"][ii],d["hidden"][ii])
    target=d["target"][ii];base=d["base"][ii]
    return delta,base,target

@torch.no_grad()
def validation(m,d,ids,amplitudes):
    vals=[];tasks=d["task"][ids].cpu().numpy()
    for k in range(0,len(ids),16):
        delta,base,target=error(m,d,ids[k:k+16])
        vals.append(torch.stack([(base+a*delta-target).square().mean((1,2,3)) for a in amplitudes],dim=1).cpu().numpy())
    rows=np.concatenate(vals)
    return np.stack([rows[tasks==t].mean(0) for t in np.unique(tasks)]).mean(0)

def fit(d,seed,mode,cfg):
    output=ROOT/"fit"/f"{mode}_{seed}";output.parent.mkdir(exist_ok=True)
    if output.with_suffix(".json").is_file():return
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    m=Adapter(d["hidden"].shape[-1],read_words(),mode).cuda()
    tr,va=[torch.where(d["split"]==i)[0].cpu().numpy() for i in (0,1)]
    q=d["sensor"][tr].flatten(0,1);m.mean.copy_(q.mean(0));m.std.copy_(q.std(0).clamp_min(.005))
    opt=torch.optim.AdamW(m.parameters(),lr=cfg["learning_rate"],weight_decay=.01)
    trace=[];best=np.inf;grad={}
    for step in range(cfg["steps"]+1):
        if step%cfg["validation_every"]==0:
            scores=validation(m,d,va,cfg["amplitudes"]);j=int(np.argmin(scores))
            trace.append(dict(step=step,scores=scores.tolist()))
            if scores[j]<best:
                best=float(scores[j]);alpha=cfg["amplitudes"][j];selected=step
                torch.save(dict(state=m.state_dict(),dim=m.left.shape[0],alpha=alpha,step=step),output.with_suffix(".pt"))
        if step==cfg["steps"]:break
        ii=rng.choice(tr,cfg["batch"]);delta,base,target=error(m,d,ii)
        if step==0 and delta.abs().max()!=0:raise ValueError("Stock parity")
        opt.zero_grad();(base+delta-target).square().mean().backward()
        if step==1:
            grad={k:float(p.grad.norm()) for k,p in (("temporal",m.temporal.in_proj_weight),("vision",m.vision[1].weight),("sensor",m.sensor.weight),("right",m.right))}
            if not all(np.isfinite(x) and x>0 for x in grad.values()):raise ValueError(grad)
        torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    torch.save(dict(state=m.state_dict(),dim=m.left.shape[0],alpha=1,step=cfg["steps"]),output.with_suffix(".last"))
    write_json(output.with_suffix(".json"),dict(seed=seed,mode=mode,alpha=alpha,step=selected,validation=trace,gradient=grad,train=len(tr),val=len(va),parameters=sum(p.numel() for p in m.parameters()),sha256=hashlib.sha256(output.with_suffix(".pt").read_bytes()).hexdigest()))
    print(mode,seed,selected,alpha,best,flush=True)

if __name__=="__main__":
    torch.set_num_threads(2);cfg=json.loads((ROOT/"protocol.json").read_text())["fit"];d=bank()
    for seed in cfg["seeds"]:
        for mode in ("current","state","turn"):fit(d,seed,mode,cfg)
    write_json(ROOT/"fits_complete.json",dict(models=9,source_hash=hashlib.sha256((ROOT/"source.json").read_bytes()).hexdigest()))
