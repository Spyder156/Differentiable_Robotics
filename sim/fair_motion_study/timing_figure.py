"""Draw the observed physical event, first boundary disagreement and both resulting robot futures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(root, study, group, role, filename):
    evidence = root / study / "verified.json"
    if not evidence.exists():
        return
    rows = json.loads(evidence.read_text())["cases"]
    selected = sorted((r for r in rows if r["group"]==group and r["mode"]=="turn" and r["arm"]=="opposite"
                       and r["first_change"] is not None and r["strict"] and r["live"]-r["replay"]==role),
                      key=lambda r:(r["seed"],r["case"]))
    if not selected:
        return
    r = selected[0]
    cohort = f"step9600_seed{r['seed']}"
    source = "anticipation" if study=="disturbance_tapes" else study
    paths = [root/source/"native"/cohort/(r["case"]+"_turn_live.npz"),
             root/study/"native"/cohort/(r["case"]+"_turn_opposite.npz")]
    with np.load(paths[0]) as a, np.load(paths[1]) as b:
        goal = [int(z["success"]) for z in (a,b)]
        pulse,change=r["pulse"],r["first_change"]
        fig=plt.figure(figsize=(12,5.2),layout="constrained",facecolor="white")
        grid=fig.add_gridspec(3,4,height_ratios=[1,1,.6])
        columns=["Before displacement","First shifted image saved","First image at/after different cuts","Terminal observation"]
        ticks=[pulse-1,pulse,change,None]
        colors=["#087963","#a94d23"]
        for y,z in enumerate((a,b)):
            times=z["frames"]
            for j,(caption,tick) in enumerate(zip(columns,ticks)):
                ax=fig.add_subplot(grid[y,j])
                if j==0:
                    frame=max(0,np.searchsorted(times,tick,side="right")-1)
                elif tick is not None:
                    frame=min(len(times)-1,np.searchsorted(times,tick))
                else:
                    frame=len(times)-1
                pair=np.concatenate((z["front"][frame],z["wrist"][frame]),axis=1)
                ax.imshow(pair);ax.set_xticks([]);ax.set_yticks([])
                for line in ax.spines.values():
                    line.set_visible(False)
                if y==0:ax.set_title(caption,fontsize=10,loc="left")
                if j==0:ax.set_ylabel(("Live timing","Opposite timing")[y],fontsize=10,color=colors[y])
                label=f"camera frame {int(times[frame])}"
                if j==3:label+="  ·  "+("goal reached" if goal[y] else "timeout")
                ax.set_xlabel(label,fontsize=8,loc="left")
        ax=fig.add_subplot(grid[2,:])
        for y,z in enumerate((a,b)):
            position=1-y
            ax.hlines(position,0,int(z["steps"]),color="#ced1d0",lw=1)
            ax.vlines(z["start"],position-.21,position+.21,color=colors[y],lw=1.5)
        for t, color, label in ((pulse,"#69508b","object moves"),(change,"#263545","first different request")):
            ax.axvline(t,color=color,lw=.9,ls="--",label=f"{label} · tick {t}")
        ax.set_yticks([1,0],["Live requests","Opposite-tape requests"],fontsize=8)
        ax.set_ylim(-.5,1.55);ax.set_xlim(0,max(int(a["steps"]),int(b["steps"])))
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_xlabel("Native control tick (20 Hz)",fontsize=9)
        ax.legend(loc="upper right",bbox_to_anchor=(1,1.42),frameon=False,ncol=2,fontsize=8)
        task=str(a["instruction"])
        fig.suptitle(task[0].upper()+task[1:]+f"   ·   {r['case']}   ·   seed {r['seed']}",fontsize=12,fontweight="bold")
        dest=root/"overview"
        for ext in ("pdf","png"):
            fig.savefig(dest/(filename+"."+ext),dpi=155,bbox_inches="tight")
        plt.close(fig)
    return r


def main(root):
    figures={}
    for study,group,role,name in (("disturbance_tapes","discovery",1,"displacement-discovery"),
                                   ("tape_replication","replication",1,"displacement-replication-gain"),
                                   ("tape_replication","replication",-1,"displacement-replication-loss"),
                                   ("tape_replication","additional_instructions",1,"displacement-additional-gain"),
                                   ("tape_replication","additional_instructions",-1,"displacement-additional-loss")):
        record=render(root,study,group,role,name)
        if record:figures[name]=record
    (root/"overview/displacement_figures.json").write_text(json.dumps(dict(
        selection="First strict case by training seed and case identifier within each indicated outcome category. Each image combines exterior (left) and wrist (right). Physical/render or terminal ticks can differ across timelines.",figures=figures), indent=2)+"\n")


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]))

