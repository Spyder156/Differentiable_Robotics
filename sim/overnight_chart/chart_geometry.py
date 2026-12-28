"""Measure rank, physical readout and numerical invertibility of the sealed charts."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from scipy.linalg import eigh
from chart import Chart
from design import ARMS,atomic


def indices(rows,ref,h):
    times=[]
    for row in rows:
        e=ref[row["id"]];t=np.arange(2*h+e["ep"]%8,e["T"],8)+e["start"];times.extend(t)
    return np.array(times)


def invert(tokens,blocks):
    for block in reversed(blocks):
        val=block.rotate(block.rotate(tokens,0),1)
        low=(block.limit*torch.tanh(block.low/block.limit)).exp()
        high=(block.limit*torch.tanh(block.high/block.limit)).exp()
        radius=val.abs()/torch.minimum(low,high)+1e-5
        lower,upper=-radius,radius
        for _ in range(32):
            candidate=(lower+upper)/2
            output=low*candidate+(high-low)*(F.softplus(candidate-block.offset)-F.softplus(-block.offset))
            smaller=output<val
            lower=torch.where(smaller,candidate,lower);upper=torch.where(smaller,upper,candidate)
        tokens=block.rotate(block.rotate((lower+upper)/2,1,True),0,True)
    return tokens


@torch.inference_mode()
def inverse_audit(model,src,ids):
    a=torch.tensor(src[ids],device="cuda",dtype=torch.float32);b=torch.tensor(src[ids-1],device="cuda",dtype=torch.float32)
    fa,fb=model(a),model(b);x=(fa-model.center)/model.scale
    restored=torch.cat((invert(x[:,:256],model.cls),invert(x[:,256:].reshape(-1,16,128),model.cells).flatten(1)),1)*model.scale+model.center
    real=(a-b).norm(dim=1);valid=real>1e-8
    ratio=((fa-fb).norm(dim=1)[valid]/real[valid]).cpu().numpy()
    factor=2 if model.mode=="bounded" else 64
    assert ratio.min()>1/factor-1e-4 and ratio.max()<factor+1e-4
    rel=(restored-a).norm()/(a-model.center).norm()
    assert float(rel)<1e-4
    return dict(frames=len(ids),nonzero=int(valid.sum()),minimum_ratio=float(ratio.min()),median_ratio=float(np.median(ratio)),maximum_ratio=float(ratio.max()),
        inverse_relative_l2=float(rel),inverse_maximum_abs=float((restored-a).abs().max()))


def run(root):
    src=root/"source";rows=json.loads((src/"static/data/design.json").read_text())["splits"]
    ref={e["ep"]:e for e in json.loads((src/"index.json").read_text())};q=np.load(src/"all_state.npy")
    pose=1000*np.column_stack((q[:,:3],np.abs(q[:,6]-q[:,7])))
    original=np.load(src/"cache/static.npy",mmap_mode="r");report={}
    for arm in ("identity",*ARMS):
        mem=original if arm=="identity" else np.load(root/arm/"cache.npy",mmap_mode="r")
        evt=report[arm]={}
        for h in (1,4):
            source={};ids=None
            for split,demos in rows.items():
                ids=indices(demos,ref,h)
                x=mem[ids].astype("f")-mem[ids-h].astype("f");y=pose[ids]-pose[ids-h]
                source[split]=x,y,ids
            tx,ty,_=source["train"];mx=tx.mean(0,dtype="d");my=ty.mean(0,dtype="d")
            sx=(tx-mx).astype("f");sy=(ty-my).astype("f");g=(sx.T@sx).astype("d")/len(tx)
            ev,axes=eigh(g);p=axes.T@((sx.T@sy).astype("d")/len(sx));scale=np.trace(g)/len(g)
            vx,vy,_=source["validation"]
            fits={}
            for penalty in (.001,.01,.1,1.,10.):
                w=axes@(p/(ev.clip(min=0)[:,None]+penalty*scale))
                fits[penalty]=(float(np.square((vx-mx)@w+my-vy).mean()),w)
            best=min(fits,key=lambda k:fits[k][0]);w=fits[best][1]
            result=evt[str(h)]={"selected_ridge":best,"splits":{}}
            for split in ("validation","unseen"):
                x,y,ids=source[split];err=(x-mx)@w+my-y
                cen=(x-x.mean(0,dtype="d")).astype("f");cov=(cen.T@cen).astype("d")/(len(x)-1)
                vals=eigh(cov,subset_by_index=[len(cov)-3,len(cov)-1],eigvals_only=True);tr=np.trace(cov)
                fast=np.linalg.norm(y[:,:3],axis=1)>np.quantile(np.linalg.norm(ty[:,:3],axis=1),.9)
                fast_jaw=np.abs(y[:,3])>np.quantile(np.abs(ty[:,3]),.9)
                result["splits"][split]=dict(n=len(x),effective_rank=float(tr**2/np.square(cov).sum()),top_three_fraction=float(vals.sum()/tr),
                    hand_error_mm=float(np.linalg.norm(err[:,:3],axis=1).mean()),aperture_error_mm=float(np.abs(err[:,3]).mean()),
                    fast_hand_error_mm=float(np.linalg.norm(err[fast,:3],axis=1).mean()),fast_aperture_error_mm=float(np.abs(err[fast_jaw,3]).mean()))
            if arm!="identity" and h==1:
                model=Chart.load(root/arm/"chart.pt","cuda")
                evt["inverse_audit"]=inverse_audit(model,original,source["unseen"][2][::4])
            print(arm,h,result["splits"]["unseen"],flush=True)
    atomic(root/"geometry_scores.json",report)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        torch.set_num_threads(2);run(Path(sys.argv[1]))
