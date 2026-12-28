"""Test held-out controls, semantics, temporal sampling and rank in fixed common coordinate widths."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from data import Dataset,robot
from motion import Heads
from servo_head import load,ridge,predict
from fork_audit import REGIONS,project
from streams import digest,write,wait

CADENCES=("mixed","dense","sparse","mixed_no_action","mixed_wrong_time","mixed_no_action_wrong_time")
OFFSETS=np.array([[16,12,8,4,0],[10,9,6,2,0],[15,7,3,1,0],[11,10,8,4,0],[4,3,2,1,0]])


def roster(ds,part):
    e=[];end=[]
    for i in ds.groups[part]:
        # Fixed thirteen observations on each complete episode, independently of model predictions.
        n=ds.length[i];at=np.unique(np.linspace(16,n-9,13).astype(int))
        if n<26:continue
        e.extend([i]*len(at));end.extend(at.tolist())
    return np.array(e),np.array(end)


def data_for(ds,e,tick,mode):
    if mode=="dense":offset=np.repeat(OFFSETS[-1:],len(e),0)
    elif mode=="sparse":offset=np.repeat(OFFSETS[:1],len(e),0)
    else:offset=OFFSETS[(e*73+tick*11)%len(OFFSETS)]
    at=tick[:,None]-offset;w=ds.batch(e,at)
    if "no_action" in mode:w["mask"].zero_()
    if "wrong_time" in mode:w["sec"]=torch.arange(5,device="cuda").float()[None].expand(len(e),-1)/20
    return w


@torch.inference_mode()
def collect(ds,m,h,part,mode,R):
    episodes,ends=roster(ds,part);feats={k:[] for k in REGIONS};cache={k:[] for k in ("motor","target","native","nref","semantic","dynamic","dref","event","prob","embed","increment")}
    for j in range(0,len(episodes),128):
        e=episodes[j:j+128];en=ends[j:j+128];w=data_for(ds,e,en,mode)
        z=m(w["x"],w["u"],w["mask"],w["sec"]);last=z[:,-1]
        act,ev=h.current(last);dz,phys=h.future(last,w["fa"],w["fm"],w["fdt"])
        velocity=last-z[:,-2];actual=w["target"]-w["x"][:,-1,None]
        for region in REGIONS:
            feats[region].append(torch.cat([project(last,region,R),project(velocity,region,R)],-1))
        label=torch.cat([(w["action"][:,:6]-ds.amu)/ds.asd,(w["action"][:,-1:]>0).float(),
                          torch.nn.functional.one_hot(w["event"],3)[:,1:].float(),w["semantic"][:,0],w["semantic"][:,1:].mean(1)],-1)
        val=dict(motor=act,target=label,native=phys*ds.p_scale*1000,nref=(robot(w["future_q"])-robot(w["q"])[:,None])*1000,
                 semantic=h.semantic(last)[:,0],dynamic=(dz-actual).square().mean((-1,-2)),dref=actual.square().mean((-1,-2)),
                 event=w["event"],prob=ev.softmax(-1),embed=last.flatten(1)@R,increment=velocity.flatten(1)@R)
        for k,v in val.items():cache[k].append(v)
    return {k:torch.cat(a) for k,a in feats.items()}, {k:torch.cat(a) for k,a in cache.items()},episodes,ends


def ap(y,score):
    y=np.asarray(y).astype(int).ravel();score=np.asarray(score).ravel()
    if not y.sum():return None
    ix=np.argsort(-score,kind="stable");a=y[ix];s=score[ix];k=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp=a.cumsum()[k];return float((np.diff(np.r_[0,tp])*tp/(k+1)).sum()/tp[-1])


def rank(x):
    z=x.float()-x.mean(0);cov=z.T@z/max(len(z)-1,1);v=torch.linalg.eigvalsh(cov.double()).clamp_min(0);p=v/v.sum().clamp_min(1e-20)
    return dict(rank=float((-(p*p.clamp_min(1e-20).log()).sum()).exp()),top3=float(p[-3:].sum()),variance=float(v.sum()/len(v)))


def headers(root,ds,method,seed,R):
    name=f"{method}_{seed}";base=root/"results/demo_audit";p=base/f"{name}.source.json"
    if p.exists():return
    m=load(root,method,seed);heads=Heads().cuda().eval();heads.load_state_dict(torch.load(root/"results/models"/(name+".pt"),weights_only=True,map_location="cuda")["heads"])
    x,y,_,_=collect(ds,m,heads,"train","mixed",R);v,vy,_,_=collect(ds,m,heads,"calibration","mixed",R)
    fit={};dec={}
    for k in REGIONS:
        candidates=[]
        for lam in (.003,.03,.3):
            reg=ridge(x[k],y["target"],lam);pr=predict(v[k],reg)
            score=float((pr[:,:6]-vy["target"][:,:6]).abs().mean()+.1*(pr[:,9:]-vy["target"][:,9:]).square().mean())
            candidates.append((score,lam,reg))
        i=min(range(len(candidates)),key=lambda j:candidates[j][0])
        fit[k]={j:q.cpu() for j,q in candidates[i][2].items()};dec[k]={"lambda":candidates[i][1],"validation":[c[:2] for c in candidates]}
    f=base/f"{name}.pt";torch.save(fit,f);write(p,dict(readouts=dec,file=digest(f),source=digest(root/"results/source_lock.json")))


def task_summary(feats,cache,regs,ids,tasks):
    out={}
    for task in np.unique(tasks):
        im=tasks==task;c={k:v[im] for k,v in cache.items()};target=c["target"];arm=(c["motor"][:,:6]-target[:,:6]).abs().mean()
        pq=(c["native"]-c["nref"]);truth=c["event"].cpu().numpy()
        group=dict(arm=float(arm),grip=float(((c["motor"][:,6]>=0)==(target[:,6]>0)).float().mean()),
                   direct_event_AP=ap(np.c_[truth==1,truth==2],c["prob"][:,1:].cpu().numpy()),
                   goal_semantic_MSE=float((c["semantic"]-target[:,9:41]).square().mean()),
                   forward_visual_R2=(1-c["dynamic"].sum(0)/c["dref"].sum(0).clamp_min(1e-9)).tolist(),
                   forward_eef_mm=pq[:,:,:3].norm(dim=-1).mean(0).tolist(),forward_jaw_mm=pq[:,:,3].abs().mean(0).tolist())
        group["state"]=rank(c["embed"]);group["increment"]=rank(c["increment"])
        group["independent"]={}
        for region in REGIONS:
            pr=predict(feats[region][im],regs[region]);group["independent"][region]=dict(arm=float((pr[:,:6]-target[:,:6]).abs().mean()),grip=float(((pr[:,6]>=.5)==(target[:,6]>0)).float().mean()),
                    command_AP=ap(np.c_[truth==1,truth==2],pr[:,7:9].cpu().numpy()),teacher_scene_mse=float((pr[:,9:41]-target[:,9:41]).square().mean()),teacher_patch_mse=float((pr[:,41:]-target[:,41:]).square().mean()))
        group["observations"]=int(im.sum());group["events"]=int(np.sum(truth>0));out[str(task)]=group
    return out


def run(root):
    wait(root/"results/fit_lock.json");ds=Dataset(root);folder=root/"results/demo_audit";folder.mkdir(exist_ok=True)
    R=torch.randn(544,160,device="cuda",generator=torch.Generator(device="cuda").manual_seed(8034))/544**.5
    arms=[(m,s) for s in (11,22,33) for m in json.loads((root/"results"/f"seed_{s}_lock.json").read_text())]
    for m,s in arms:headers(root,ds,m,s,R)
    write(folder/"source_lock.json",dict(readouts={f"{m}_{s}":digest(folder/f"{m}_{s}.source.json") for m,s in arms},code=digest(Path(__file__)),time=time.time()))
    for method,seed in arms:
        tag=f"{method}_{seed}";dest=folder/f"{tag}.json"
        if dest.exists():continue
        m=load(root,method,seed);heads=Heads().cuda().eval();heads.load_state_dict(torch.load(root/"results/models"/(tag+".pt"),weights_only=True,map_location="cuda")["heads"])
        regs=torch.load(folder/f"{tag}.pt",weights_only=True,map_location="cuda");out={};exact={}
        for part in ("calibration","familiar","unseen"):
            out[part]={}
            for mode in CADENCES:
                x,c,ids,t=collect(ds,m,heads,part,mode,R);tasks=np.array([ds.rows[i]["task"] for i in ids]);out[part][mode]=task_summary(x,c,regs,ids,tasks)
                if mode=="mixed":
                    for k in ("motor","target","prob","native","nref","dynamic","dref"):
                        exact[part+"_"+k]=c[k].half().cpu().numpy()
                    exact[part+"_task"]=tasks;exact[part+"_ids"]=ids;exact[part+"_ticks"]=t
        np.savez_compressed(folder/(tag+"_examples.npz"),**exact);write(dest,dict(method=method,seed=seed,results=out,lock=digest(folder/"source_lock.json")))
        print("Fixed episode audit",tag,flush=True)
    write(folder/"complete.json",dict(results={f"{m}_{s}":digest(folder/f"{m}_{s}.json") for m,s in arms}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
