"""Fit action-identical fresh and stale camera readers using source demonstrations only."""
from pathlib import Path
import hashlib,io,json,os,sys,zipfile
import torch
import numpy as np
from torch.nn import functional as F
from attention_motor import Refiner
from adapter import Arrival

ROOT=Path(os.environ.get("ARRIVAL_ROOT","/workspace/attention_arrival"))
def write_json(p,data):
    tmp=p.with_suffix(".part");tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(p)
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bank(parent,archive=None):
    manifest=json.loads((ROOT/"parent/source.json").read_text());fields={k:[] for k in ("launch","arrive","q","goal","task","h","held","action","split")}
    for label in ("train","validation"):
        for file,checksum in sorted(manifest[label+"_files"].items()):
            p=ROOT/"calibration"/file
            original=p.read_bytes() if archive is None else archive.read("calibration/"+file)
            arrival=(ROOT/"arrived"/file).read_bytes() if archive is None else archive.read("arrived/"+file)
            if hashlib.sha256(original).hexdigest()!=checksum:raise ValueError(p)
            task=int(p.stem.split("_")[1])
            with np.load(io.BytesIO(original)) as z,np.load(io.BytesIO(arrival)) as arrived:
                if not np.array_equal(arrived["ticks"],z["ticks"]+4):raise ValueError(file)
                rgb=torch.as_tensor(z["rgb"],device="cuda")
                curr=torch.as_tensor(np.concatenate((z["rgb"][:,-1:],arrived["arrival_rgb"]),axis=1),device="cuda")
                q=torch.as_tensor(z["robot"],device="cuda");anchor=torch.as_tensor(z["plan"],device="cuda")
                goals=parent.goal_table[task][None].expand(len(q),-1)
                with torch.no_grad():
                    prediction,h,_=parent(rgb,q,anchor,passes=1,goal=goals)
                    held=anchor+parent.scales[1]*(prediction[:,0]-anchor)
                for k,v in (("launch",rgb),("arrive",curr),("goal",goals),("q",arrived["robot"]),("h",h[:,0]),("held",held),("action",z["actions"]),("task",np.full(len(rgb),task)),("split",np.full(len(rgb),int(label=="validation")))):
                    fields[k].append(torch.as_tensor(v,device="cuda"))
    return {k:torch.cat(v) for k,v in fields.items()}

def predict(net,ds,i):
    return net(ds["launch"][i],ds["arrive"][i],ds["q"][i],ds["goal"][i],ds["h"][i],ds["held"][i],ds["action"][i,:4])
@torch.no_grad()
def validation(net,ds,ids):
    scores=[];scales=(0,.25,.5,1)
    for i in np.array_split(ids,4):
        delta=predict(net,ds,i);held=ds["held"][i,4:];target=ds["action"][i,4:]
        scores.append(torch.stack([torch.stack(((held[...,:6]+a*delta[...,:6]-target[...,:6]).abs().mean((1,2)),((net.jaw_logit(held,delta,a)>=0)!=(target[...,6]>=0)).float().mean(1)),dim=1) for a in scales],1).cpu().numpy())
    tasks=ds["task"][ids].cpu().numpy();v=np.concatenate(scores)
    return np.stack([v[tasks==t].mean(0) for t in np.unique(tasks)]).mean(0)
def fit(parent,ds,seed,stale):
    name=("stale" if stale else "arrival")+f"_{seed}";dir=ROOT/"fit";dir.mkdir(exist_ok=True);ck=dir/(name+".pt")
    if ck.with_suffix(".json").exists():return
    torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Arrival(parent,stale).cuda()
    tr,va=[torch.where(ds["split"]==k)[0].cpu().numpy() for k in (0,1)]
    opt=torch.optim.AdamW(net.parameters(),lr=.00025);best=np.inf;stats=[];grad={}
    for step in range(601):
        if step%150==0:
            result=validation(net,ds,va);objective=result[:,0]+.15*result[:,1];ix=int(np.argmin(objective));stats.append(dict(step=step,means=result.tolist()))
            if objective[ix]<best:
                best=float(objective[ix]);picked=step;alpha=(0,.25,.5,1)[ix]
                torch.save(net.state_dict(),ck)
        if step==600:break
        i=rng.choice(tr,32,replace=False);delta=predict(net,ds,i);plan=ds["held"][i,4:]+delta;target=ds["action"][i,4:]
        if step==0 and delta.abs().max()!=0:raise ValueError("Failed exact carry parity")
        loss=F.smooth_l1_loss(plan[...,:6],target[...,:6],beta=.15)+.2*F.binary_cross_entropy_with_logits(net.jaw_logit(ds["held"][i,4:],delta,1.),(target[...,6]>=0).float())
        opt.zero_grad();loss.backward()
        if step==1:
            grad={k:float(p.grad.norm()) for k,p in (("read",net.editor.visual_mix.in_proj_weight),("execute",net.executed.weight),("goal",net.editor.goal.weight))}
            if not all(np.isfinite(v) and v>0 for v in grad.values()):raise ValueError(grad)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
    info=dict(mode=name,sha=hashfile(ck),alpha=alpha,step=picked,points=stats,gradient=grad,train=len(tr),validation=len(va))
    write_json(ck.with_suffix(".json"),info);print(name,picked,alpha,best,flush=True)
if __name__=="__main__":
    parent=Refiner.load(ROOT/"parent/two_11.pt","cuda");torch.set_num_threads(1)
    if "--stdin" in sys.argv:
        with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as archive:ds=bank(parent,archive)
    else:ds=bank(parent)
    for seed in (11,22,33):
        for stale in (False,True):fit(parent,ds,seed,stale)
    write_json(ROOT/"fit_complete.json",dict(models=6,parent=hashfile(ROOT/"parent/two_11.pt")))
