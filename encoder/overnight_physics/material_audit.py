"""Compare fixed and learned visual transport on every registered physical trajectory and source split."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from material_fit import ARMS,SEEDS,tensor,Examples
from material_model import VisualTail,Transport
from streams import FrameReader,digest,write,wait
from servo_head import ridge,predict


def ablate_actions(action,mode):
    if mode=="no_proposal":return torch.zeros_like(action)
    if mode=="wrong_direction":
        x=action.clone();x[:,:,:3]=-x[:,:,:3];return x
    return action


@torch.inference_mode()
def sample(row,view,net,arm):
    hh=row["h"];ss=[];pp=[]
    for k in range(0,len(hh),16):
        s,p=view(tensor(hh[k:k+16]));ss.append(s);pp.append(p)
    scene=torch.cat(ss);patch=torch.cat(pp);compact=net.compact(scene,patch)
    if row["kind"]=="demo":
        motor=net.motor(compact[4:4+len(row["action"])]);return dict(motor=motor,action=tensor(row["action"]),embed=compact)
    pair=row["pair"];idx=row["index"];iq=np.array([[idx[int(t)] for t in v] for v in pair]);ia,ib=iq.T
    source=compact[ia];dest=compact[ib];true=compact[:len(idx)];detector=torch.cat([true,true-true[torch.arange(len(true),device="cuda").sub(1).clamp_min(0)]],1)
    y=tensor(row["contact"][row["ticks"]])
    # Include only genuine on-time physical labels. A separate future action proposal is used solely for forecasting.
    dt=pair[:,1]-pair[:,0];mask=torch.arange(8,device="cuda")[None]<tensor(dt)[:,None]
    a=np.zeros((len(pair),8,7),np.float32)
    for j,(s,t) in enumerate(pair):a[j,:t-s]=row["action"][s:t]
    a=tensor(a);truth=tensor(row["delta"]);weight=tensor(row["weight"]);moving=tensor(row["motion"]);target=tensor(row["patch"])[ib]
    inv=net.inverse(dest-source)*8
    qq=row["q"][pair[:,1]]-row["q"][pair[:,0]];q=tensor(np.c_[qq[:,:3],qq[:,-2]-qq[:,-1]])*1000
    def weighted(x,w):
        return (x*w).sum((1,2))/w.sum((1,2)).clamp_min(1)
    stats={}
    for mode in ("true_proposal","no_proposal","wrong_direction","wrong_time"):
        path=ablate_actions(a,mode);msk=mask if mode!="wrong_time" else torch.arange(8,device="cuda")[None].expand_as(mask)<1
        pred,delta,res,conf=net(scene[ia],patch[ia],path,msk,arm)
        if arm=="fixed_address":applied=torch.zeros_like(delta)
        else:applied=delta
        epe=(applied-truth).norm(dim=-1);model_error=(pred-target).square().mean(-1)
        ref=(tensor(row["patch"])[ia]-target).square().mean(-1)
        stats[mode]=torch.stack([weighted(epe,moving),weighted(truth.norm(dim=-1),moving),weighted(epe,(weight-moving).clamp_min(0)),
                    weighted(model_error,moving),weighted(ref,moving),weighted(model_error,weight),weighted(ref,weight),
                    (inv[:,:3]-q[:,:3]).norm(dim=-1),(inv[:,3]-q[:,3]).abs()],1).cpu().numpy()
    optics=np.array([[idx[int(t)],v] for t,v in row["opt"].items()])
    optics_delta=(compact[optics[:,0]]-compact[optics[:,1]]).reshape(-1,17,32).square().mean(-1).sqrt()
    actual_delta=(dest-source).reshape(-1,17,32).square().mean(-1).sqrt()
    stats.update(dt=dt,contact=row["contact"][pair[:,1]],optical=optics_delta.cpu().numpy(),physical=actual_delta.cpu().numpy(),
        photo=row["photometric"],raw_camera_px=row["opt_px"],n_moving=moving.sum((1,2)).cpu().numpy())
    return dict(detector=detector,y=y,stats=stats,embed=true,feature_target=q)


def avgprecision(p,y):
    p=p.detach().cpu().numpy();y=y.detach().cpu().numpy()
    result=[]
    for j in range(y.shape[1]):
        order=np.argsort(-p[:,j],kind="stable");truth=y[order,j];result.append(float(((truth.cumsum()/(1+np.arange(len(truth))))*truth).sum()/max(1,truth.sum())))
    return result


@torch.inference_mode()
def run(root):
    out=root/"results/material";wait(out/"frozen.json");reader=FrameReader(root);ds=Examples(root);folder=out/"audit";folder.mkdir(exist_ok=True)
    for seed in SEEDS:
        for method in ARMS:
            tag=f"{method}_{seed}";dest=folder/(tag+".json")
            if dest.exists():continue
            ck=torch.load(out/"models"/(tag+".pt"),weights_only=True,map_location="cuda");view=VisualTail(reader);view.load_state_dict(ck["vision"]);view.eval()
            net=Transport().cuda().eval();net.load_state_dict(ck["transport"])
            cache={}
            def get(p):
                rows=ds.groups["surface",p]
                for k in rows:cache[k]=sample(ds.items[k],view,net,method)
                return torch.cat([cache[k]["detector"] for k in rows]),torch.cat([cache[k]["y"] for k in rows])
            x,y=get("train");v,q=get("calibration");candidates=[]
            for l in (.003,.03,.3,3):
                reg=ridge(x,y,l);ap=avgprecision(predict(v,reg),q);candidates.append((float(np.mean(ap)),l,reg))
            best=max(range(len(candidates)),key=lambda j:candidates[j][0]);read=candidates[best][2]
            write(folder/(tag+".source.json"),dict(frozen=digest(out/"frozen.json"),lambda_=candidates[best][1],source=[i[:2] for i in candidates],code=digest(Path(__file__))))
            for p in ("newlayout","newtask"):get(p)
            summaries={};records={};demo={}
            for part in ("calibration","newlayout","newtask"):
                summary={}
                for key in ds.groups["surface",part]:
                    a=cache[key];pred=predict(a["detector"],read);summary[key]=dict(task=ds.items[key]["group"],frames=len(pred),positive=a["y"].sum(0).int().tolist(),AP=avgprecision(pred,a["y"]))
                    for k,vv in a["stats"].items():records[key+"_"+k]=vv
                    records[key+"_scores"]=pred.half().cpu().numpy();records[key+"_labels"]=a["y"].cpu().numpy().astype("uint8")
                summaries[part]=summary
            for part in ("calibration","familiar","withheld"):
                demo[part]={}
                for key in ds.groups.get(("demo",part),[]):
                    feat=sample(ds.items[key],view,net,method);act=feat["action"];prediction=feat["motor"];mae=(prediction[:,:6]*ds.ad[:6]+ds.am[:6]-act[:,:6]).abs().mean()
                    demo[part][key]=dict(task=ds.items[key]["group"],arm=float(mae),jaw=float(((prediction[:,6]>=0)==(act[:,6]>=0)).float().mean()),frames=len(act))
            native=folder/(tag+".npz");np.savez_compressed(native,**records)
            write(dest,dict(native=summaries,demo=demo,sha=digest(native),labels="touch any free object; bilateral grasp of a free object",schema="Rows ordered by material protocol pair. For each proposal mode: moving endpoint flow error px, moving zero-field error px, static endpoint error px, moving forecast MSE, moving no-change MSE, visible all forecast MSE, visible all no-change MSE, independent native inverse arm mm and jaw mm. EPE for fixed address computed for applied zero displacement."))
            print("all material outcomes",tag,flush=True)
    write(folder/"complete.json",dict(results={f"{m}_{s}":digest(folder/f"{m}_{s}.json") for m in ARMS for s in SEEDS}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.root)
