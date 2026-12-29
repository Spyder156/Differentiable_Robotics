"""Show the immutable cutter on real intervention histories and native terminal futures."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np


def read(p):return json.loads(p.read_text())


def choose(panel):
    # Same selection rule for both cohorts; other outcomes remain in the complete tables.
    chosen=[]
    for side in (1,-1):
        candidates=[z for z in panel if z["benefit"]==side and z["a"]!=z["b"] and int(z["b"])==int(side>0)]
        if not candidates:candidates=[z for z in panel if z["benefit"]==side]
        if candidates:chosen.append(sorted(candidates,key=lambda z:z["id"])[0])
    return chosen


def build(root,cohort):
    b=root/"encoder_ablation";fixed=b/"fixed_cutter"
    if cohort=="fresh":
        src=b/"recovery_replication";assert (src/"verified.json").is_file()
        rows=[json.loads(x) for x in (src/"cases.jsonl").read_text().splitlines()]
        for r in rows:r["instruction"]=None
    else:
        src=root/"evidence/recovery";rows=read(b/"recovery_credit/rows.json")[60:]
    fits={phase:[read(fixed/"fits"/f"angle_{phase}_{s}.json") for s in (11,22,33)] for phase in ("intact","true")}
    selection=[]; data=read(fixed/(cohort+".json"))["scores"]["positive"]["all"]
    for row in rows:
        key=row["id"];name=key.split("/")[-1]
        i=fits["intact"][0]["ids"].index(key)
        pre=src/"prefix"/("test" if cohort=="original" else "")/(name+".npz")
        paths=[src/"branches"/("test" if cohort=="original" else "")/(name+"_"+s+".npz") for s in ("carry","decision")]
        goals=[]
        for p in paths:
            with np.load(p)as z:goals.append(int(z["goal"]))
        choices=[np.mean([d["prediction"][i] for d in fits[k]])>0 for k in ("intact","true")]
        selection.append(dict(id=key,i=i,pre=pre,paths=paths,benefit=goals[1]-goals[0],goals=goals,a=choices[0],b=choices[1]))
    selected=choose(selection);assert len(selected)==2
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    fig=plt.figure(figsize=(13,8.25),facecolor="#fcfcf8")
    fig.text(.045,.956,"Can task outcomes teach the mixer where to turn?",fontsize=23,fontweight="bold",color="#1c3031")
    fig.text(.046,.921,"One fixed threshold per motor fit. Only the mixer receives reward gradients. Each panel holds the observed physical history fixed.",fontsize=11,color="#425456")
    gs=GridSpec(2,6,figure=fig,wspace=.24,hspace=.59,left=.045,right=.965,bottom=.20,top=.80,width_ratios=[1,1,1,1.65,1,1])
    for row,item in enumerate(selected):
        with np.load(item["pre"])as f:
            t=int(f["decision"]);camera=f["rgb"];ticks=f["ticks"];instruction=str(f["instruction"])
        name="Retry succeeds" if item["benefit"]>0 else "Continuing succeeds"
        fig.text(.046,.846-row*.374,f"{'A' if row==0 else 'B'}   {name}   ·   {instruction}",fontsize=11,fontweight="bold",color="#243b3d")
        for j,dt in enumerate((-8,-4,0)):
            ax=fig.add_subplot(gs[row,j]);ax.imshow(camera[np.flatnonzero(ticks==t+dt)[0]]);ax.axis("off")
            ax.set_title("Decision frame" if dt==0 else f"{-dt*50} ms earlier",fontsize=9)
        ax=fig.add_subplot(gs[row,3]);i=item["i"]
        for j,k in enumerate(("intact","true")):
            U=np.array([d["bend"][i]-d["source_median"] for d in fits[k]])
            ax.scatter(U,[j-.16,j,j+.16],s=35,color=("#6c7b79","#146951")[j],zorder=3)
        ax.axvline(0,color="#5c6360",lw=1,ls="--");ax.set_yticks([0,1],["Initial","Trained"]);ax.set_ylim(-.45,1.45)
        ax.grid(axis="x",alpha=.16);ax.set_xlabel("Bend minus fixed cutoff");ax.set_title("Three motor fits",fontsize=9);ax.tick_params(labelsize=8)
        for j,(p,desc) in enumerate(zip(item["paths"],("Continue","Retry"))):
            with np.load(p) as f:im=f["rgb"][-1]
            ax=fig.add_subplot(gs[row,j+4]);ax.imshow(im);ax.axis("off");ok=item["goals"][j];ax.set_title(desc+" · "+("solved" if ok else "missed"),fontsize=9,color="#0a694e" if ok else "#993f35")
    at=data["outcomes"]["angle/true"];base=data["outcomes"]["angle/intact"];sh=data["outcomes"]["angle/exchanged"];direct=data["outcomes"]["reference/direct/adapted"]
    fig.text(.046,.13,f"All {at['n']} conditions   |   Initial mixer {base['a']} solves     Reward-trained mixer {at['a']}     Exchanged calibration rewards {sh['a']}     Direct learned gate {direct['a']}",fontsize=12,fontweight="bold")
    fig.text(.046,.082,"Each dot uses both 192-dimensional unit tangents. The decision averages the three fits’ calibrated utilities. Images at right are actual terminal states.",fontsize=9)
    fig.text(.046,.054,"Examples use the first alphabetical condition in each causal outcome group where training corrected the decision, falling back to the first group member.",fontsize=9)
    out=root/"reader";stem="fixed-cutter-"+cohort
    for ext in ("pdf","png"):fig.savefig(out/(stem+"."+ext),dpi=150,facecolor=fig.get_facecolor())
    plt.close(fig)
    (out/(stem+"-cases.json")).write_text(json.dumps([dict(id=x["id"],goals=x["goals"]) for x in selected],indent=2))


if __name__=="__main__":build(Path(sys.argv[1]),sys.argv[2])

