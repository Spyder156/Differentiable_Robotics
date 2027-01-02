"""Show the median historical grip event alongside the full allocation distribution."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(root, archive):
    rows = json.loads((root/"diagnostics/historical_contact.json").read_text())["rows"]
    events = sorted((r for r in rows if r.get("shuffled") is not None),
                    key=lambda r:(r["factor"], r["case"], r["seed"]))
    row = events[len(events)//2]
    tape = archive/"trials"/f"intention_{row['seed']}_5400_geometry"/(row["case"]+".npz")
    tick = row["tick"]
    with np.load(tape, allow_pickle=False) as d:
        cuts = d["launch"]
        anchor = np.searchsorted(cuts,tick,side="right")-1
        start, end = map(int,cuts[anchor:anchor+2])
        timestamps = d["frame_ticks"]
        indices = [np.abs(timestamps-t).argmin() for t in (start-5,tick+1,end+3)]
        frames = d["frames"][indices]
        ticks = timestamps[indices]
        goal = str(d["instruction"])
    bg, ink, teal, orange = "#f6f5ef", "#20362e", "#197b69", "#bd682b"
    fig=plt.figure(figsize=(9.3,5.3),facecolor=bg,layout="constrained")
    grid=fig.add_gridspec(3,4,width_ratios=[1,1,1,2.6],height_ratios=[1,1,.37])
    for i in range(3):
        for view in range(2):
            ax=fig.add_subplot(grid[view,i])
            ax.imshow(frames[i,view],interpolation="nearest")
            ax.set_xticks([]);ax.set_yticks([])
            if not view:
                ax.set_title(f"Control {ticks[i]}",fontsize=10)
            if i==0:
                ax.set_ylabel(("External","Wrist")[view])
            for sp in ax.spines.values():
                sp.set_visible(False)
    line=fig.add_subplot(grid[2,:3])
    lo,hi=max(0,start-14),end+13
    for left,right in zip(cuts[:-1],cuts[1:]):
        if right>=lo and left<=hi:
            line.barh(0,right-left,left=left,color=teal if left==start else "#c2d1c8",
                      height=.42,edgecolor=bg)
    line.axvline(tick,color=orange,linewidth=2)
    line.set(xlim=(lo,hi),ylim=(-.25,.25),yticks=[],xlabel="Control index · green marks the active chunk")
    line.spines[:].set_visible(False)
    ax=fig.add_subplot(grid[:,3],facecolor=bg)
    unique=sorted({v["factor"] for v in events})
    ax.barh(range(len(unique)),[sum(v["factor"]==x for v in events) for x in unique],
            color=[teal if x>1 else "#9eada6" for x in unique])
    ax.set(yticks=range(len(unique)),yticklabels=[f"{x:.2f}×" for x in unique],
           xlabel="Number of first sustained grasps",title="Weight on the grasp command")
    ax.spines[["right","top"]].set_visible(False)
    fig.suptitle(f"{goal.capitalize()}\nMedian-weight execution · grasp command {tick} · chunk length {end-start}",
                 fontsize=15,fontweight="bold",color=ink)
    path=root/"report"/"historical_grasp.png"
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=170,facecolor=bg)
    plt.close(fig)
    print(row["case"],row["seed"],tick,start,end,path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("archive",type=Path)
    a=p.parse_args()
    draw(a.root,a.archive)
