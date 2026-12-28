"""Independent regional readouts on native action outcomes, with command and clock interventions."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from data import Dataset
from servo_head import load, singleton, ridge, predict
from streams import digest,write,wait

REGIONS=("scene","mean_patch","local_patch","all")
VIEWS=("clean","shifted","known_action","hold_image_known","no_actions","wrong_clock","no_actions_wrong_clock","frame_only")


def project(z,region,R):
    if region=="scene":return z[...,0,:]
    if region=="mean_patch":return z[...,1:,:].mean(-2)
    if region=="local_patch":return z[...,1:,:].flatten(-2)@R[32:]
    return z.flatten(-2)@R


def paired(x,y,region,R):
    current=project(x,region,R);other=project(y,region,R)
    return torch.cat([other-current,current],-1)


@torch.inference_mode()
def collect(ds,m,ids,horizon,view):
    fr=[];initial=[];qs=[]
    for j in range(0,len(ids),12):
        w=ds.fork_batch(ids[j:j+12],horizon,int(view=="shifted"),drop_end_action=view not in ("known_action","hold_image_known"))
        x=w["x"];b,k,t,n,d=x.shape
        if view=="hold_image_known":
            x=x.clone();x[:,:,-1]=w["end"][:,:1]
        if view in ("no_actions","no_actions_wrong_clock"):w["mask"].zero_()
        if view in ("wrong_clock","no_actions_wrong_clock"):
            w["sec"]=torch.arange(t,device=x.device)[None,None].expand(b,k,-1).float()/20
        if view=="frame_only":
            zz=singleton(m,x[:,:,-1]);prior=singleton(m,x[:,0,-2])
        else:
            z=m(x.reshape(-1,t,n,d),w["u"].reshape(-1,t,8,7),w["mask"].reshape(-1,t,8),w["sec"].reshape(-1,t)).reshape(b,k,t,n,d)
            zz=z[:,:,-1];prior=z[:,0,-2]
        fr.append(zz);initial.append(prior[:,None].expand_as(zz));qs.append(w["delta_q"]*1000)
    return torch.cat(initial),torch.cat(fr),torch.cat(qs)


def scores(y,q):
    ideal=torch.arange(7,device=q.device);correct=(y[...,:7].argmax(-1)==ideal).float().mean(-1)
    err=y[...,7:]-q
    return torch.stack([correct,err[...,:3].norm(dim=-1).mean(-1),err[...,3].abs().mean(-1)],-1)


def calibrate(root,ds,method,seed,R):
    p=root/"results/fork_audit";tag=f"{method}_{seed}";marker=p/(tag+".source.json")
    if marker.exists():return
    model=load(root,method,seed);models={};meta={}
    for h in (4,8):
        s,z,q=collect(ds,model,ds.fork_groups["train"],h,"clean");sv,zv,qv=collect(ds,model,ds.fork_groups["validation"],h,"clean")
        truth=torch.eye(7,device=q.device)[None].expand(len(q),-1,-1)
        for region in REGIONS:
            xx=paired(s,z,region,R);xv=paired(sv,zv,region,R);cand=[]
            for lam in (.003,.03,.3):
                reg=ridge(xx,torch.cat([truth,q],-1),lam);pred=predict(xv,reg);sc=scores(pred,qv).mean(0)
                obj=sc[1]+.5*sc[2]+10*(1-sc[0]);cand.append((float(obj),lam,sc.tolist(),reg))
            best=min(range(len(cand)),key=lambda j:cand[j][0]);key=f"{h}_{region}";models[key]={k:v.cpu() for k,v in cand[best][3].items()}
            meta[key]=dict(lambda_chosen=cand[best][1],validation=[x[:3] for x in cand])
    ck=p/(tag+".pt");torch.save(models,ck);write(marker,dict(method=method,seed=seed,model=digest(root/"results/models"/(tag+".pt")),
                                                        frozen_probes=digest(ck),validation=meta,roster=digest(root/"forks/lock.json")))


def geometry(clean,shifted):
    # The arbitrary whitened visual units can differ in scale across cameras; report absolute RMS and a ratio.
    delta=clean-clean[:,:1];opt=clean-shifted
    res={}
    for key,sl in [("scene",slice(0,1)),("patch",slice(1,17))]:
        ph=delta[:,:,sl].square().mean((-1,-2)).sqrt()
        jit=opt[:,:,sl].square().mean((-1,-2)).sqrt().mean(-1)
        res[key]=torch.stack([ph[:,1],ph[:,2:].mean(1),jit,ph[:,1]/jit.clamp_min(1e-8),ph[:,2:].mean(1)/jit.clamp_min(1e-8)],-1).cpu().numpy()
    return res


@torch.inference_mode()
def test(root,ds,method,seed,R):
    folder=root/"results/fork_audit";tag=f"{method}_{seed}";m=load(root,method,seed)
    regs=torch.load(folder/(tag+".pt"),map_location="cuda",weights_only=True);dest=folder/(tag+".npz")
    if dest.exists():return
    export={};splits=("validation","same_task_validation","test")
    for grp in splits:
        ids=ds.fork_groups[grp]
        export[grp+"_ids"]=ids
        for h in (4,8):
            reference=None
            for view in VIEWS:
                x,z,q=collect(ds,m,ids,h,view)
                if view=="clean":reference=z
                if view=="shifted":
                    for k,v in geometry(reference,z).items():export[f"{grp}_{h}_{k}_geometry"]=v
                for reg in REGIONS:
                    pred=predict(paired(x,z,reg,R),regs[f"{h}_{reg}"])
                    name=f"{grp}_{h}_{view}_{reg}"
                    export[name]=scores(pred,q).cpu().numpy()
                    if grp=="test":
                        export[name+"_prediction"]=pred.half().cpu().numpy()
                if grp=="test":export[f"{grp}_{h}_truth_mm"]=q.cpu().numpy()
    np.savez_compressed(dest,**export)


def run(root):
    folder=root/"results/fork_audit";folder.mkdir(exist_ok=True)
    wait(root/"results/fit_lock.json");ds=Dataset(root)
    R=torch.randn(544,192,device="cuda",generator=torch.Generator(device="cuda").manual_seed(2519))/544**.5
    keys=[]
    for s in (11,22,33):
        for m in json.loads((root/"results"/f"seed_{s}_lock.json").read_text()):
            calibrate(root,ds,m,s,R);keys.append((m,s))
    write(folder/"source_lock.json",dict(fits=digest(root/"results/fit_lock.json"),probes={f"{m}_{s}":digest(folder/f"{m}_{s}.source.json") for m,s in keys},program=digest(Path(__file__)),time=time.time(),
        schema="per native start, exact seven-way action class accuracy, mean XYZ mm error, mean jaw mm error; physical geometry = jaw paired RMS, arm paired RMS, optical RMS, jaw/optical, arm/optical"))
    for m,s in keys:test(root,ds,m,s,R);print("Native independent readout",m,s,flush=True)
    write(folder/"complete.json",dict(scores={f"{m}_{s}":digest(folder/f"{m}_{s}.npz") for m,s in keys},source=digest(folder/"source_lock.json")))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
