"""Differentiable action-conditioned region transport with and without measured surface supervision."""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from material_model import Transport,VisualTail,warp
from streams import FrameReader,digest,write,wait

ARMS=("frozen","fixed_address","image_transport","measured_transport")
SEEDS=(11,22,33)
N=1400
WEIGHTS=dict(semantic=.13,motor=.65,inverse=.40,forecast=.58,material=.16,flow=.18,same_pose=.06)
def tensor(x):return torch.as_tensor(np.asarray(x),device="cuda").float()


class Examples:
    def __init__(self,root):
        self.root=root;self.directory=Path("/tmp/nightcam_panels");self.items={};self.groups={}
        registry=root/"results/material";m=json.loads((registry/"protocol.json").read_text());demo=json.loads((registry/"demo_cache.json").read_text())["rows"]
        for row in demo+[dict(kind="surface",**r) for r in m["rows"]]:
            key=row["key"];loc=self.directory/key;self.groups.setdefault((row["kind"],row["part"]),[]).append(key)
            d=np.load(loc/"labels.npz");data={k:d[k] for k in d.files};d.close();data.update(kind=row["kind"],group=row.get("task_group",row.get("task")),key=key,h=np.load(loc/"hidden.npy",mmap_mode="r"))
            if row["kind"]=="surface":
                data["index"]={int(t):i for i,t in enumerate(data["ticks"])}
                data["opt"]={int(t):i+len(data["ticks"]) for i,t in enumerate(data["opt_ticks"])}
                flow=data["backward"].astype(np.float32);mask=data["valid_backward"]
                data["delta"]=(flow*mask[...,None]).sum(-2)/np.maximum(mask.sum(-1,keepdims=True),1)
                data["weight"]=mask.mean(-1).astype("float32");data["motion"]=(np.linalg.norm(data["delta"],axis=-1)>.35)*data["weight"]
            self.items[key]=data
        du=[self.items[k]["action"] for k in self.groups["demo","train"]]
        self.am=tensor(np.concatenate(du).mean(0));self.ad=tensor(np.concatenate(du).std(0)).clamp_min(.04)
    def get(self,part,rng,n=6,keys=None):
        which=self.groups["surface",part] if keys is None else keys;keys=rng.choice(which,n)
        ex=[]
        for key in keys:
            a=self.items[key];k=int(rng.integers(len(a["pair"])));s,t=map(int,a["pair"][k]);i=a["index"][s];j=a["index"][t]
            ok=int(rng.choice(list(a["opt"])));o=a["index"][ok];e=a["opt"][ok]
            ctl=np.zeros((8,7),np.float32);ctl[:t-s]=a["action"][s:t]
            q=a["q"][t]-a["q"][s];meas=np.r_[q[:3], q[-2]-q[-1]]*1000
            ex.append(dict(key=key,s=s,t=t,i=i,j=j,ho=a["h"][o],he=a["h"][e],h=a["h"][i],ht=a["h"][j],
                scene=a["scene"][i],patch=a["patch"][i],gt=a["patch"][j],ctl=ctl,mask=np.arange(8)<(t-s),meas=meas,
                delta=a["delta"][k],weight=a["weight"][k],motion=a["motion"][k]))
        batch={k:tensor(np.stack([x[k] for x in ex])) for k in ex[0] if k not in ("key","s","t","i","j")}
        return batch,ex
    def demo(self,part,rng,n):
        rows=[]
        for key in rng.choice(self.groups["demo",part],n):
            d=self.items[key];t=int(rng.integers(len(d["action"])));i=t+4 # registered motor start follows four context images
            rows.append((d["h"][i],d["action"][t],d["scene"][i],d["patch"][i]))
        return tuple(tensor(np.stack(t)) for t in zip(*rows))


def masked(x,w):
    return (x*w).sum()/w.sum().clamp_min(1)
def weighted(x,b):
    return .7*masked(x,b["motion"])+.3*masked(x,b["weight"])
def huber(a,b):return F.smooth_l1_loss(a,b,beta=.5)
def single_step(view,net,data,arm,part,rng,n,tune):
    b,_=data.get(part,rng,n)
    demo_part=part if ("demo",part) in data.groups else "withheld"
    hd,ad,cd,pd=data.demo(demo_part,rng,n)
    # Two alternating pairs of identical physical time with a small real extrinsic camera translation.
    h=torch.cat([b["h"],b["ht"],hd,b["ho"][:2],b["he"][:2]],0)
    if arm=="frozen":
        with torch.no_grad():sc,pt=view(h)
    else:sc,pt=view(h)
    s,ss,sd,so,se=sc.split([n,n,n,2,2]);z,zz,zd,zo,ze=pt.split([n,n,n,2,2])
    compact=net.compact(s,z);actual=net.compact(ss,zz)-compact
    action=net.motor(net.compact(sd,zd));inverse=net.inverse(actual)
    predicted,flow,innov,conf=net(s,z,b["ctl"],b["mask"],arm)
    target=b["gt"];eth=(predicted-target).square().mean(-1)
    sem=.5*(huber(z,b["patch"])+huber(zd,pd))+.5*(huber(s,b["scene"])+huber(sd,cd))
    physical=huber(inverse,b["meas"]/8)
    motor=huber(action[:,:6],(ad[:,:6]-data.am[:6])/data.ad[:6])+.35*F.binary_cross_entropy_with_logits(action[:,6],(ad[:,6]>=0).float())
    loss=WEIGHTS["semantic"]*sem+WEIGHTS["motor"]*motor+WEIGHTS["inverse"]*physical+WEIGHTS["forecast"]*weighted(eth,b)
    opt=((se-so).square().mean()+ (ze-zo).square().mean())*.5;loss+=WEIGHTS["same_pose"]*opt
    truth=b["delta"];epe=(flow-truth).norm(dim=-1);original=(b["patch"]-target).square().mean(-1)
    # The renderer's per-pixel correspondence is privileged training supervision in only one arm.
    if arm=="measured_transport":
        eq=warp(z,truth);flow_loss=F.smooth_l1_loss(flow/3,truth/3,reduction="none").mean(-1)
        loss+=WEIGHTS["flow"]*weighted(flow_loss,b)+WEIGHTS["material"]*weighted((eq-target).square().mean(-1),b)
    elif arm in ("fixed_address","image_transport","frozen"):
        eq=z if arm=="fixed_address" else warp(z,flow)
        loss+=WEIGHTS["material"]*weighted((eq-target).square().mean(-1),b)
    vals=dict(arm=(action[:,:6]*data.ad[:6]+data.am[:6]-ad[:,:6]).abs().mean(),jaw=((action[:,6]>=0)==(ad[:,6]>=0)).float().mean(),
              inverse_mm=(inverse*8-b["meas"]).norm(dim=-1).mean(),physical_visual=weighted(eth,b),original_visual=weighted(original,b),
              moving_epe=masked(epe,b["motion"]),static_epe=masked(epe,(b["weight"]-b["motion"]).clamp_min(0)),
              moving_reference=masked(truth.norm(dim=-1),b["motion"]),optical_energy=opt,semantic=sem,transport=flow.abs().mean(),
              motion_coverage=b["motion"].mean(),world=z.std(0).square().mean(),residual=innov.abs().mean())
    return loss,vals


def summarise(d):
    return {k:float(np.mean([float(v[k]) for v in d])) for k in d[0]}

@torch.inference_mode()
def score(view,net,data,arm,part,steps=24):
    rng=np.random.default_rng(9977);stats=[]
    for _ in range(steps):stats.append(single_step(view,net,data,arm,part,rng,6,False)[1])
    metrics=summarise(stats)
    metrics["source_criterion"]=metrics["arm"]+.025*metrics["inverse_mm"]+.2*metrics["physical_visual"]/max(metrics["original_visual"],1e-5)
    return metrics


def train(root,ds,reader,arm,seed,steps):
    folder=root/"results/material/models";folder.mkdir(exist_ok=True);tag=f"{arm}_{seed}";dest=folder/(tag+".json")
    if dest.exists():return
    torch.manual_seed(seed);net=Transport().cuda();view=VisualTail(copy.deepcopy(reader)).cuda()
    optimizer=torch.optim.AdamW([dict(params=view.parameters(),lr=4e-6 if arm!="frozen" else 0.),dict(params=net.parameters(),lr=.00035)],weight_decay=.008)
    rng=np.random.default_rng(77100+seed);best=float("inf");vals=[];audit={};start=time.monotonic()
    for step in range(1,steps+1):
        loss,_=single_step(view,net,ds,arm,"train",rng,6,True)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        if step==2:
            audit=dict(transformer_l2=float(sum((p.grad.float().square().sum() for p in view.block.parameters() if p.grad is not None),loss.new_zeros(())).sqrt()),
                       field_l2=float(sum((p.grad.float().square().sum() for p in net.flow.parameters() if p.grad is not None),loss.new_zeros(())).sqrt()))
        torch.nn.utils.clip_grad_norm_(list(view.parameters())+list(net.parameters()),2);optimizer.step()
        if step not in {1,200,600,1000,steps}:continue
        m=score(view,net,ds,arm,"calibration");vals.append(dict(step=step,metrics=m,sec=round(time.monotonic()-start,1)))
        if m["source_criterion"]<best:
            best=m["source_criterion"];chosen=step
            p=folder/(tag+".pt");temp=p.with_suffix(".partial");torch.save(dict(method=arm,seed=seed,step=step,vision={k:v.detach().cpu() for k,v in view.state_dict().items()},transport={k:v.detach().cpu() for k,v in net.state_dict().items()}),temp);temp.replace(p)
        write(folder/(tag+".progress.json"),dict(train=vals,gradients=audit));print(tag,step,round(best,4),flush=True)
    write(dest,dict(method=arm,seed=seed,step=chosen,sha=digest(folder/(tag+".pt")),history=vals,gradients=audit))


def run(root,steps):
    folder=root/"results/material";wait(folder/"material_cache.json")
    sources=dict(material=digest(folder/"material_cache.json"),demo=digest(folder/"demo_cache.json"),arms=list(ARMS),seeds=list(SEEDS),steps=steps,objective=WEIGHTS,
                 code={s:digest(root/"code"/s) for s in ("material_model.py","material_fit.py","material_cache.py")})
    p=folder/"training_lock.json"
    if p.exists():assert json.loads(p.read_text())==sources
    else:write(p,sources)
    data=Examples(root);reader=FrameReader(root)
    for seed in SEEDS:
        for arm in ARMS:train(root,data,reader,arm,seed,steps)
    rows={f"{a}_{s}":digest(folder/"models"/f"{a}_{s}.pt") for a in ARMS for s in SEEDS}
    write(folder/"frozen.json",dict(weights=rows,source=digest(p)))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--steps",type=int,default=N);a=p.parse_args();torch.set_num_threads(1);run(a.root,a.steps)
