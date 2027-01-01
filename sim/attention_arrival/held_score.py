"""Compare camera recency on held expert commands, preserving every other input."""
import hashlib,io,json,os,sys,zipfile
from pathlib import Path
import numpy as np
import torch
from attention_motor import Refiner
from adapter import Arrival

ROOT=Path(os.environ["ARRIVAL_ROOT"])

def estimate(rows,tasks):
    # Macro-average instructions so unequal demo counts do not set their weights.
    means=np.stack([rows[tasks==t].mean(0) for t in np.unique(tasks)])
    draw=np.random.default_rng(2027).integers(len(means),size=(10000,len(means)))
    return dict(mean=means.mean(0).tolist(),ci95=np.quantile(means[draw].mean(1),[.025,.975],axis=0).tolist())

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    archive=zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read()))
    parent=Refiner.load(ROOT/"parent/two_11.pt","cuda")
    nets={}
    for seed in (11,22,33):
        for name in ("arrival","stale"):
            key=f"{name}_{seed}";path=ROOT/"fit"/(key+".pt");info=json.loads(path.with_suffix(".json").read_text())
            assert hashlib.sha256(path.read_bytes()).hexdigest()==info["sha"]
            net=Arrival(parent,name=="stale").cuda().eval()
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cuda"))
            nets[key]=(net,info["alpha"])
    data={};tasks=[];ids=[];flips={};jaw_errors={};changed={}
    for k in sorted(archive.namelist()):
        if not k.startswith("calibration/"):continue
        name=k.split("/")[1];task=int(name.split("_")[1])
        with np.load(io.BytesIO(archive.read(k))) as z,np.load(io.BytesIO(archive.read("arrived/"+name))) as ar:
            torchify=lambda x:torch.as_tensor(x,device="cuda")
            rgb=torchify(z["rgb"]);fresh=torchify(np.concatenate((z["rgb"][:,-1:],ar["arrival_rgb"]),axis=1))
            robot=torchify(z["robot"]);current=torchify(ar["robot"]);base=torchify(z["plan"]);actions=torchify(z["actions"])
            goals=parent.goal_table[task:task+1].expand(len(rgb),-1);pred,h,_=parent(rgb,robot,base,passes=1,goal=goals)
            launch=base+parent.scales[1]*(pred[:,0]-base)
            targets=actions[:,4:];carry=launch[:,4:]
            programs={"carry":carry}
            for key,(net,alpha) in nets.items():
                delta=net(rgb,fresh,current,goals,h[:,0],launch,actions[:,:4])
                programs[key]=net.apply(carry,delta,alpha)
                if not net.stale:
                    swap=net(rgb,rgb,current,goals,h[:,0],launch,actions[:,:4]);programs["delayed_"+key]=net.apply(carry,swap,alpha)
            for key,p in programs.items():
                a=(p[...,:6]-targets[...,:6]).abs().mean((1,2))
                jaw=((p[...,6]>=0)!=(targets[...,6]>=0))
                f=((p[...,6]>=0)!=(carry[...,6]>=0))
                data.setdefault(key,[]).append(torch.stack((a,jaw.float().mean(1)),-1).cpu().numpy())
                flips[key]=flips.get(key,0)+int(f.sum());jaw_errors[key]=jaw_errors.get(key,0)+int(jaw.sum())
            tasks+=([task]*len(rgb));ids.extend([[name,int(t)] for t in z["ticks"]])
    tasks=np.array(tasks);assert len(ids)==660 and len(np.unique(tasks))==12
    a={k:np.concatenate(v) for k,v in data.items()}
    for k in ("arrival","stale","delayed_arrival"):a[k]=np.mean([a[k+"_"+str(s)] for s in (11,22,33)],0)
    pairs={}
    for first,second in (("arrival","stale"),("arrival","delayed_arrival"),("arrival","carry"),("stale","carry")):
        d=a[first]-a[second];pairs[first+"__minus__"+second]=dict(**estimate(d,tasks),lower_arm=int((d[:,0]<0).sum()),higher_arm=int((d[:,0]>0).sum()))
    print(json.dumps(dict(windows=len(ids),tasks=len(np.unique(tasks)),episodes=len(set(i[0] for i in ids)),commands=6*len(ids),
        metrics=["arm_mae","jaw_sign_error"],observation="Demonstration targets after the decision; no simulator success measured here.",
        per_seed={k:estimate(v,tasks)["mean"] for k,v in a.items()},comparisons=pairs,jaw_flips=flips,jaw_errors=jaw_errors),indent=2))
if __name__=="__main__":main()
