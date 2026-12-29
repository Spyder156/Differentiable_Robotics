"""Render one inspectable, deterministic source contrast from actual two-camera records."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drive import NATIVE,LOCAL


def render():
    manifest=json.loads((LOCAL/"source_manifest.json").read_text())
    rows=manifest["selected"]
    examples=[r for r in rows if not manifest["returns"][r["id"]]["carry"]]
    entry=(examples or rows)[0];uid=entry["id"];fork=entry["start"];arm=entry["arm"]
    branches=NATIVE/"source/branches"
    count=min(entry["native_controls"],manifest["availability"][uid]["native_controls"])-fork
    offsets=[0,min(12,count-1),min(40,count-1),count-1]
    fig=plt.figure(figsize=(12,8.0),layout="constrained",facecolor="#f8f8f5")
    groups=fig.add_gridspec(3,4,height_ratios=[1,1,.65])
    fig.suptitle("What the shared action decoder learns from a recovery",fontsize=20,fontweight="semibold")
    colors=("#385b75","#b34f27")
    ax=fig.add_subplot(groups[2,0:2]);grip=fig.add_subplot(groups[2,2:])
    receipt=dict(id=uid,arm=arm,fork=fork,selection="First registered successful exercised retry whose carry failed, else first successful exercised retry.",frames={})
    for row,(branch,label,color)in enumerate(zip(("carry",arm),("Original policy","Source recovery"),colors)):
        with np.load(branches/f"{uid}_{branch}.npz")as d:
            receipt["frames"][branch]=[]
            for col,offset in enumerate(offsets):
                panel=fig.add_subplot(groups[row,col]);goal=fork+offset
                # At the fork choose the last existing camera sample at/before the action.
                ix=max(0,int(np.searchsorted(d["frames"],goal,side="right")-1));actual=int(d["frames"][ix])
                white=np.full((128,3,3),244,np.uint8)
                pair=np.concatenate((d["rgb"][ix],white,d["wrist"][ix]),axis=1)
                panel.imshow(pair);panel.axis("off")
                panel.set_title(f"{label} · tick {actual}",color=color,fontsize=11)
                receipt["frames"][branch].append(actual)
            q=d["q"].astype(float);a=d["a"].astype(float);t=np.arange(len(a))-fork
            use=(t>=-10)&(t<=min(count-1,80))
            ax.plot(t[use],1000*(q[use,2]-q[fork,2]),label=label,color=color,lw=2.3)
            grip.step(t[use],a[use,6],where="post",color=color,lw=2,label=label)
            receipt[branch+"_success"]=int(d["success"])
    ax.set_ylabel("Vertical hand displacement (mm)")
    grip.set_ylabel("Applied gripper command")
    for panel in (ax,grip):
        panel.axvline(0,color=".55",lw=.8);panel.set_xlabel("Native controls after the decision")
        panel.spines[["top","right"]].set_visible(False);panel.legend(frameon=False,fontsize=8)
    grab=LOCAL/"source_recovery.png";fig.savefig(grab,dpi=148,bbox_inches="tight")
    (LOCAL/"source_recovery.json").write_text(json.dumps(receipt,indent=2))


if __name__=="__main__":render()
