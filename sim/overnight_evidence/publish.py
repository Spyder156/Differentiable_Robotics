"""Publish a portable result page and paper figures from complete archived observations."""
import json
from pathlib import Path
import numpy as np
import markdown
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch
from bank import R

def acquisition_figure(root):
    info=json.loads((root/"physics_inventory.json").read_text())
    manifests={r["id"]:r for r in map(json.loads,(root/"manifest.jsonl").read_text().splitlines())}
    pair=next(r for r in sorted(info["pairs"],key=lambda v:v["id"]) if r["split"]=="newtask" and r["mode"] in ("slip","slick") and r["opposite"] and r["nominal_held"])
    f,axes=plt.subplots(2,4,figsize=(10.3,5.15));f.subplots_adjust(left=.16,right=.98,top=.85,bottom=.11,wspace=.03,hspace=.26)
    for i,uid in enumerate((pair["nominal_id"],pair["id"])):
        with np.load(root/"data/newtask"/(uid+".npz")) as d:
            ticks=d["ticks"];t0=int(d["ref_close"]);t1=int(d["decision"]);ix=int(d["truth_target"]);height=1000*(d["truth_positions"][:,ix,2]-d["truth_z0"][ix]);indices=[np.argmin(abs(ticks-t0)),np.argmin(abs(ticks-t1))]
            for j,(cam,at) in enumerate([("rgb",0),("wrist",0),("rgb",1),("wrist",1)]):
                u=indices[at];a=axes[i,j];a.imshow(d[cam][u]);a.set(xticks=[],yticks=[])
                for spine in a.spines.values():spine.set_visible(False)
                if i==0:a.set_title(("Exterior","Wrist")[j%2]+(" at close" if not at else " after lift"),fontsize=10,pad=7)
                if not j:a.set_ylabel(("Nominal","Hidden "+str(d["mode"]))[i],fontsize=11,fontweight="medium")
                a.text(.02,-.04,f"t = {ticks[u]} · rise {height[u]:+.0f} mm",transform=a.transAxes,fontsize=8,va="top")
            title=str(d["language"]).strip()
    f.suptitle("Do the same controls acquire the instructed object?",x=.16,y=.98,ha="left",fontsize=16,fontweight="bold")
    f.text(.16,.90,title,fontsize=10);f.text(.16,.018,"Identical applied actions. Camera images and object rise come from native simulation. Selection uses the first held-out hidden-contact pair with a changed outcome.",fontsize=7.9)
    return f

def outcomes_figure(root):
    sums=json.loads((root/"summary.json").read_text());rows=sums["physical"];r=json.loads((root/"recovery/outcomes.json").read_text());f,ax=plt.subplots(1,3,figsize=(12.5,4.5));f.subplots_adjust(left=.08,right=.99,top=.82,bottom=.24,wspace=.44)
    modes=["nominal","offset_near","offset_far","slick","slip"];xx=np.arange(len(modes));colors=["#33655c","#80a89a","#bf8758","#a44c2e","#69392c"]
    for j,k in enumerate(modes):
        v=rows["all/"+k];y=v["held"]/v["n"];ax[0].bar(j,y,color=colors[j]);ax[0].text(j,y+.025,str(v["held"]),ha="center",fontsize=9)
    ax[0].set(xticks=xx,xticklabels=["Nominal","Near","Far","Slick","Slip"],ylim=(0,1),ylabel="Fraction stably acquiring target",title="A   Native physical outcomes")
    keys=["instruction_condition","prefix_state","prefix_vision","causal_all","prefix_all"]
    for split,color,off,label in [("newlayout","#248269",-.1,"Familiar instruction"),("newtask","#ad6036",.1,"New instruction")]:
        for j,k in enumerate(keys):
            v=sums["within_condition_and_priors"][split]["methods"][k]["within_condition"]["all"]["equally_weighted_strata"]
            ci=np.array(v["cluster95"])+.5 # stored as difference versus random ranking
            ax[1].errorbar(j+off,v["first"],yerr=[[max(0,v["first"]-ci[0])],[max(0,ci[1]-v["first"])]],fmt="o",color=color,capsize=2,ms=5,label=label if j==0 else None)
    ax[1].axhline(.5,color="#85918d",lw=.8,ls="--");ax[1].set(xticks=np.arange(5),xticklabels=["Prior","State","Vision","Causal","Prefix"],ylim=(0,1.03),ylabel="Equal-stratum pair ranking",title="B   Fixed disturbance and tape")
    ax[1].legend(frameon=False,loc="lower left",fontsize=7.5)
    ks=["always_carry","hash_matched_prefix_calls","prefix_state_decision_b50","prefix_all_decision_b50","always_decision"]
    for i,k in enumerate(ks):
        d=r["budgets"]["all"][k];y=d["goal"]/d["n"];ax[2].bar(i,y,color="#397767" if i==3 else "#a2b3ab");ax[2].text(i,y+.02,str(d["goal"]),ha="center",fontsize=8)
    ax[2].set(xticks=np.arange(len(ks)),xticklabels=["Carry","Hash","State","Prefix","Always"],ylim=(0,1),ylabel="Native task success",title="C   Recovery under frozen gates")
    for a in ax:
        a.spines[["top","right"]].set_visible(False);a.tick_params(axis="x",labelrotation=25,labelsize=8);a.set_title(a.get_title(),fontsize=11,fontweight="bold",loc="left")
    f.text(.08,.035,"A: counts over 718 same-command groups.  B: complete task-cluster resampling, three averaged model fits.  C: 180 prospective native starts, reference-conditioned actuator.",fontsize=8)
    return f

def architecture(root):
    f,ax=plt.subplots(figsize=(12,4.1));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
    nodes=[(.012,.27,.18,.50,"Matched native scene","Same seven controls\nNominal / target offset /\nlatent contact change"),
           (.225,.27,.18,.50,"Causal observations","Exterior + wrist RGB\nMeasured wrist and fingers\nPrevious applied command"),
           (.438,.27,.18,.50,"Shared observer","Frozen DINO per view\nGoal-conditioned mixer\n128D temporal states"),
           (.65,.54,.16,.30,"Acquisition head","Read current and\nearlier closure tokens"),
           (.65,.13,.16,.30,"Signed full turn","Incoming and outgoing\nunit-tangent change"),
           (.84,.54,.15,.30,"Native retry","Carry or reacquire\nActual goal and cost"),
           (.84,.13,.15,.30,"Cross-object test","Match motion and time\nExclude family and tape")]
    for x,y,w,h,t,txt in nodes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.006,rounding_size=.014",fc="#edf4ee" if x<.64 else "#f7f1e8",ec="#899c92",lw=.85))
        ax.text(x+.009,y+h-.063,t,fontsize=10.6,fontweight="bold",va="top");ax.text(x+.009,y+h-.147,txt,fontsize=9.2,va="top",linespacing=1.4)
    for x1,y1,x2,y2 in [(.194,.52,.224,.52),(.407,.52,.437,.52),(.618,.52,.648,.68),(.618,.52,.648,.28),(.812,.69,.838,.69),(.812,.28,.838,.28)]:
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=11,color="#52635a",lw=1))
    ax.text(.01,.98,"Physical evidence from acquisition through action",fontsize=16,fontweight="bold",va="top")
    ax.text(.01,.035,"Hidden native object pose, contact and goal predicates supply training/evaluation labels. The deployed gate and visual correction receive ordinary sensor inputs.",fontsize=9)
    return f

def main():
    out=R/"publication";out.mkdir(exist_ok=True)
    figs={"architecture":architecture(R),"physical_pair":acquisition_figure(R),"matched_outcomes":outcomes_figure(R)}
    for name,f in figs.items():
        f.savefig(out/(name+".pdf"),bbox_inches="tight");f.savefig(out/(name+".png"),dpi=180,bbox_inches="tight");plt.close(f)
    md=(R/"summary.md").read_text()
    html=markdown.markdown(md,extensions=["tables","toc"])
    pic=lambda k,t:'<figure><img src="publication/'+k+'.png" alt="'+t+'"><figcaption>'+t+' · <a href="publication/'+k+'.pdf">Vector PDF</a></figcaption></figure>'
    first=html.index("</p>")+4;html=html[:first]+pic("architecture","Native evidence and control pipeline")+html[first:]
    for start,key,title in [("Recognition on different","physical_pair","One actual held-out pair"),("Can recognition improve","matched_outcomes","Full registered populations")]:
        off=html.find(start);end=html.find("</h2>",off)+5;html=html[:end]+pic(key,title)+html[end:]
    style="*{box-sizing:border-box}body{margin:0;background:#f8f7f2;color:#172923;font:16px/1.6 system-ui}main{max-width:1000px;padding:36px 24px;margin:auto}header{display:flex;gap:18px;flex-wrap:wrap;border-bottom:1px solid #bbc7bd;padding-bottom:10px}h1{font-size:clamp(32px,5vw,55px);line-height:1.09;letter-spacing:-.05em;max-width:840px}h2{font-size:27px;line-height:1.2;margin-top:1.7em}a{color:#05604b}p,li{max-width:84ch}img{width:100%;height:auto}figure{margin:18px 0}figcaption{color:#4a6057;font-size:13px}table{border-collapse:collapse;width:100%;background:white;margin:16px 0}th,td{border-bottom:1px solid #d4ded5;padding:6px 9px;font-size:14px}th{background:#e6eee7}td:first-child{overflow-wrap:anywhere}@media(max-width:620px){main{padding:14px 9px}table{display:block;overflow-x:auto}}"
    head='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Physical evidence of acquisition</title><style>'+style+'</style><main><header><a href="reader/index.html">Matched cameras</a><a href="atlas/index.html">Turn atlas</a><a href="control_reader/index.html">Native recoveries</a><a href="gentle/index.html">Bounded contact replication</a><a href="summary.json">Measurements</a></header>'
    (R/"index.html").write_text(head+html+"</main></html>")

if __name__=="__main__":main()
