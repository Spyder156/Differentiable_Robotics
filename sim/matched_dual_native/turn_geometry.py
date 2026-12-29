"""Recover the exact clock computation up to archived fp16 state rounding from native tapes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F


def reconstruct(model, path):
    with np.load(path) as f:
        h=torch.as_tensor(f["state"].astype("f"))
        cuts=f["launch"];plan=f["proposal"];u=f["utility"]
        t=np.flatnonzero(np.isfinite(u))
        native=u[t];phase=t%20
        sampled=np.maximum(0,t[:,None] + np.array([-4,-2,0]))
        local=h[sampled]
        held=torch.tensor(plan[np.searchsorted(cuts,t,side="left")-1])
        ac=torch.as_tensor(np.maximum(0,phase[:,None]+np.array([-4,-2,0])))
        mask=torch.arange(20)[None,None,:]>=ac[...,None]
        remaining=model.norm("a",held)[:,None]*mask[...,None]
        ages=ac.float()/20
        plan_context=model.plan(torch.cat((torch.cat((remaining,mask[...,None].float()),-1).flatten(-2),
                                           ages[...,None],1-ages[...,None]),-1))
        turn_surface=local+model.path(torch.cat((local,plan_context),-1))
        direction=F.normalize(model.direction(plan_context[:,-1] + .5*(turn_surface[:,0] + turn_surface[:,1])),dim=-1)
        before=F.normalize(turn_surface[:,1]-turn_surface[:,0],dim=-1,eps=1e-5)
        after=F.normalize(turn_surface[:,2]-turn_surface[:,1],dim=-1,eps=1e-5)
        running=(direction*(after-before)).sum(-1)*np.sqrt(96)+model.offset
        radians=torch.arccos((before*after).sum(-1).clamp(-1,1))
        score=running.detach().numpy();path3=turn_surface.detach().numpy()
        error=np.abs(native-score)
        choose=np.isin(t,cuts)
        assert np.array_equal(choose,(native>0)|(phase==15))
        predicted=(score>0)|(phase==15)
        flat=path3.reshape(-1,96);center=flat.mean(0);cov=np.cov(flat-center,rowvar=False)
        eig,axis=np.linalg.eigh(cov);vec=axis[:,-3:][:,::-1]
        # Align arbitrary PCA signs for reproducible plotting.
        vec*=np.sign(vec[np.argmax(abs(vec),axis=0),np.arange(3)])
        xyz=(path3-center)@vec
        return dict(ticks=t,cuts=choose,forced=phase==15,score=native,approx_score=score,xyz=xyz.astype("f"),
                    degrees=np.rad2deg(radians.detach().numpy()),frames=f["frames"],rgb=f["rgb"],wrist=f["wrist_rgb"],
                    task=str(f["task_name"]),success=bool(f["success"]),variance=float(eig[-3:].sum()/eig.sum()),
                    decision_matches=int(np.count_nonzero(choose==predicted)),
                    median_score_diff=float(np.median(error)),max_score_diff=float(error.max()))


def figure(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    fig=plt.figure(figsize=(13,3.45*len(rows)+.65),facecolor="#faf9f3")
    gs=GridSpec(len(rows),4,figure=fig,width_ratios=(1.75,1,1,1.05),hspace=.44,wspace=.42,
                left=.06,right=.97,bottom=.055,top=.93)
    for i,(name,result) in enumerate(rows):
        ticks=result["ticks"];available=ticks[ticks>=40]
        base=int(available[0]//20)*20 if len(available) else 0
        row=np.flatnonzero((ticks>=base)&(ticks<base+20));end=row[-1]
        for k,(key,label) in enumerate((("rgb","Exterior camera"),("wrist","Wrist camera"))):
            ax=fig.add_subplot(gs[i,k+1]);t=ticks[end];fr=max(0,np.searchsorted(result["frames"],t,side="right")-1)
            ax.imshow(result[key][fr]);ax.axis("off");ax.set_title(label,fontsize=10)
            ax.text(.5,-.12,f"Latest stored image · tick {result['frames'][fr]}",ha="center",transform=ax.transAxes,fontsize=8)
        surf=fig.add_subplot(gs[i,0],projection="3d")
        for j in row:
            x=result["xyz"][j];last=j==end
            surf.plot(*x.T,color="#ae4937" if last else "#417e83",alpha=1 if last else .38,
                      lw=2.6 if last else 1.3,marker="o",ms=4 if last else 2)
        surf.set_axis_off()
        surf.set_title(name.replace("_"," ")+"  ·  ordered vectors",fontsize=11,loc="left")
        surf.text2D(.0,-.03,f"3D PCA · {100*result['variance']:.0f}% of episode variance",transform=surf.transAxes,fontsize=8)
        ax=fig.add_subplot(gs[i,3]);ax.axhline(0,color="#888",ls="--",lw=.8)
        ax.plot(ticks[row]-base,result["score"][row],"o-",c="#307b7d",ms=3)
        ax.scatter([ticks[end]-base],[result["score"][end]],c="#ae4937",s=35,zorder=3)
        ax.set_xlim(4.4,15.6);ax.set_xticks([5,10,15]);ax.set_xlabel("Age of queued plan",fontsize=8)
        ax.set_title("Recorded timing score",fontsize=10);ax.tick_params(labelsize=8)
        reason="limit reached" if result["forced"][end] else "positive score"
        ax.text(0,-.33,f"Replan at {ticks[end]} · {reason}",transform=ax.transAxes,fontsize=8)
    fig.suptitle("The surface used to choose a new action plan",x=.06,ha="left",fontsize=18,fontweight="bold",y=.995)
    fig.savefig(destination,dpi=130)
    plt.close(fig)


@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    sys.path.insert(0,str(a.runtime))
    from model import ActorPolicy
    policy=ActorPolicy.load(a.weight,device="cpu")
    dest=a.root/"geometry"/a.tag;dest.mkdir(parents=True,exist_ok=True)
    rows=[];examples={};weight_sha=hashlib.sha256(a.weight.read_bytes()).hexdigest()
    for path in sorted((a.root/"trials"/a.tag).glob("*_i12.npz")):
        with np.load(path)as f:assert str(f["weight_sha256"])==weight_sha
        v=reconstruct(policy.model,path)
        keys=("ticks","cuts","forced","score","approx_score","xyz","degrees","variance")
        np.savez_compressed(dest/(path.stem+".npz"),**{k:v[k] for k in keys})
        rows.append(dict(id=path.stem,decisions=len(v["ticks"]),matches=v["decision_matches"],
                         max_abs=v["max_score_diff"],median_abs=v["median_score_diff"],pca3_variance=v["variance"]))
        if path.stem in ("spatial_t00_i12","goal_t04_i12","10_t00_i12"):
            examples[path.stem]=v
    proof=dict(cases=len(rows),reached=sum(r["decisions"]for r in rows),reconstructed_decision_matches=sum(r["matches"]for r in rows),
               weight_sha256=weight_sha,max_utility_abs=max((r["max_abs"] for r in rows),default=None),rows=rows,
               basis="Three visualization axes fit per episode to all actually reached triples of 96-D plan-conditioned vectors, including all three ordered points. This descriptive PCA uses the completed tape; the deployed clock acts in all 96 dimensions with only arrived observations.",
               precision="Actor emitted FP32 native score and decisions. Verification uses archived FP16 per-tick temporal states, the actual previously held full plan and frozen learned weights, with no endpoint fields.")
    (dest/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")
    figpath=dest/"native_turns.png"
    if len(examples)==3:
        figure([(name,examples[name])for name in ("spatial_t00_i12","goal_t04_i12","10_t00_i12")],figpath)
    print(proof["cases"],proof["reached"],proof["reconstructed_decision_matches"],proof["max_utility_abs"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("tag");p.add_argument("weight",type=Path)
    p.add_argument("--runtime",type=Path,required=True);main(p.parse_args())
