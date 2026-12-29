"""Draw the matched native attention result and its physical acquisition outcomes."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


GREEN = "#08745b"
RED = "#aa4b3b"
INK = "#182d35"
GRAY = "#657778"
PALE = "#e1e8e5"


def read(path):
    return json.loads(path.read_text())


def paired_trials(base, rows):
    records = []
    for row in rows:
        trial = f"{row['suite']}_t{row['task']:02d}_i{row['init']:02d}"
        paths = [base / "native" / f"{trial}_{mode}_{row['seed']}.npz"
                 for mode in ("full", "mature_prefix")]
        gain = row["full"]["goal"] - row["mature_prefix"]["goal"]
        records.append((row, paths, gain))
    return records


def image(fig, box, pixels, caption):
    ax = fig.add_axes(box)
    ax.imshow(pixels, interpolation="nearest")
    ax.axis("off")
    ax.text(.5, -.025, caption, ha="center", va="top", fontsize=8,
            color=GRAY, transform=ax.transAxes)


def show_case(fig, bottom, title, paths, expected):
    with np.load(paths[0]) as left, np.load(paths[1]) as right:
        assert int(left["success"]) - int(right["success"]) == expected
        assert np.array_equal(left["a"][:20], right["a"][:20])
        assert np.array_equal(left["img"][:21], right["img"][:21])
        task = str(left["task_name"]).replace("_", " ")
        fig.text(.045,bottom+.188,title,weight="bold",fontsize=14,color=INK)
        fig.text(.045,bottom+.158,task[0].upper()+task[1:],fontsize=9,color=GRAY)
        fi = np.flatnonzero(left["frames"] <= 20)[-1]
        image(fig,[.045,bottom+.012,.15,.126],left["rgb"][fi],f"Shared scene · tick {left['frames'][fi]}")
        for j, (z, method) in enumerate(((left,"Revise"),(right,"Mask"))):
            state = "solved" if z["success"] else "timed out"
            image(fig,[.216+j*.173,bottom+.012,.15,.126],z["rgb"][-1],f"{method} · {state} · t={z['frames'][-1]}")
        at = np.flatnonzero(left["launch"]==20)[0]
        assert np.array_equal(left["observation_ticks"][at],right["observation_ticks"][at])
        delta = left["memory"][at].astype(float) - right["memory"][at].astype(float)
        rms = np.sqrt(np.mean(delta**2,axis=1))
        assert rms[-1] == 0
        mt = fig.add_axes([.62,bottom+.033,.33,.085])
        mt.bar(np.arange(len(rms)), rms, color=[GREEN]*11+[INK],width=.8)
        mt.set_xticks([0,5,11], labels=["Oldest", "6th", "Newest"])
        mt.set_ylabel("RMS",fontsize=8)
        mt.set_title("Change in each 192-coordinate memory at tick 20",loc="left",fontsize=9)
        mt.spines[["right","top"]].set_visible(False)
        mt.tick_params(labelsize=7)
        mt.text(11,0,"0",ha="center",va="bottom",fontsize=8,color=INK)


def build(root):
    base=root/"token_maturity"
    assert read(base/"verified.json")["independent_hdd_rescore"]
    rows=read(base/"outcomes.json")
    records=paired_trials(base,rows)
    order=lambda r:(r[0]["suite"],r[0]["task"],r[0]["init"],r[0]["seed"])
    # Use the first alphabetical observed gain and the sole observed loss.
    gains=sorted((r for r in records if r[2]==1),key=order)
    losses=sorted((r for r in records if r[2]==-1),key=order)
    assert (len(gains),len(losses))==(28,1)
    g=read(base/"scores.json")["groups"]
    fig=plt.figure(figsize=(11.5,9.0),facecolor="white")
    fig.text(.045,.95,"What changes when the robot can reinterpret earlier frames?",fontsize=19,weight="bold",color=INK)
    fig.text(.045,.905,"Same trained motor, instruction, starting scene and first 20 controls. One readout lets each old frame use",fontsize=11,color=INK)
    fig.text(.045,.879,"later observations in its current window. The paired readout masks those observations for that frame.",fontsize=11,color=INK)
    labels=["Original panel","Second panel","Both panels"]
    values=[g[k+"/all"]["contrasts"]["full/mature_prefix"]["goal"] for k in ("original","replication","all")]
    ax=fig.add_axes([.18,.635,.41,.177])
    for i,(label,v) in enumerate(zip(labels,values)):
        for off,field,color in ((.13,"a",GREEN),(-.13,"b",GRAY)):
            pct=100*v[field]/v["n"]
            ax.barh(i+off,pct,height=.22,color=color)
            ax.text(pct+1.8,i+off,f"{v[field]}/{v['n']}",va="center",fontsize=9,color=INK)
    ax.set_xlim(0,103);ax.set_ylim(2.5,-.45);ax.set_yticks(range(3),labels)
    ax.set_xticks([0,25,50,75,100]);ax.set_xlabel("Whole-task success (%)",fontsize=9)
    ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0)
    fig.text(.18,.838,"■ Reinterpret earlier frames",fontsize=10,color=GREEN)
    fig.text(.38,.838,"■ Mask later observations",fontsize=10,color=GRAY)
    full=g["all/all"]["contrasts"]["full/mature_prefix"]
    fig.text(.64,.794,"28 gains  ·  1 loss",fontsize=18,weight="bold",color=GREEN)
    lo,hi=full["goal"]["task_interval"]
    fig.text(.64,.749,f"Whole-task difference  +28.1 points\n95% task interval  +{lo*100:.1f} to +{hi*100:.1f}",fontsize=10,linespacing=1.55,color=INK)
    hold=full["held"]
    fig.text(.64,.67,f"Measured target held ≥25 mm up\n{hold['a']}/{hold['n']} with revision, {hold['b']}/{hold['n']} with masking",fontsize=10,linespacing=1.5,color=INK)
    show_case(fig,.333,"A native rollout gained",gains[0][1],1)
    show_case(fig,.083,"The native rollout lost",losses[0][1],-1)
    fig.text(.045,.023,"32 native starts across 16 instructions and 3 motor seeds. Films show the last recorded image of each rollout. RMS uses all 192 coordinates per slot.",fontsize=8,color=GRAY)
    out=root/"reader"/"observed-attention"
    fig.savefig(out.with_suffix(".png"),dpi=155)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


if __name__=="__main__":
    build(Path(sys.argv[1]))

