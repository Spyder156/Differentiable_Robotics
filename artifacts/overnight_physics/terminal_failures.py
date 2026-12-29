"""Reconstruct target acquisition in starts with no successful timing alternative."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STAGES=("No finger contact","Contact without grasp","Grasp without held lift","Held lift, goal unfinished")


def paths(base,row):
    k=row["id"]
    if row["mode"] in ("slick","slip"):
        return [base/"recovery_surprise/test/branches"/f"{k}_{b}.npz" for b in ("carry","early_retry","late_retry")]
    return [base/"recovery_early/test/branches"/(k+"_carry.npz"),base/"recovery_early/test/branches"/(k+"_decision.npz"),
            base/"recovery_timing/test/branches"/(k+"_late_retry.npz")]


def build(study):
    base=study/"encoder_ablation";root=base/"recovery_surprise"
    outcome=json.loads((root/"independent_scores.json").read_text())
    rows=json.loads((root/"case_records.json").read_text());failures=[]
    for row in rows:
        if any(row["outcomes"].values()):continue
        best=(-1,-1.)
        item={}
        for branch,p in zip(("carry","early retry","late retry"),paths(base,row)):
            with np.load(p) as z:
                assert not bool(z["goal"])
                j=int(z["truth_target"]);g=z["truth_grasp"][:,j]
                h=z["truth_positions"][:,j,2]-z["truth_z0"][j]
                lifts=g&(h>=.025);touch=z["truth_touch"][:,j].any(axis=1)
                stage=3 if lifts.any() else 2 if g.any() else 1 if touch.any() else 0
                peak=float(h[g].max()) if g.any() else 0.
                if (stage,peak)<=best:continue
                best=(stage,peak)
                index=int(np.where(g,h,-np.inf).argmax()) if g.any() else int(np.argmax(touch))
                item=dict(id=row["id"],instruction=row["instruction"],mode=row["mode"],layout=row["init"],
                          stage=STAGES[stage],reference_target=str(z["truth_objects"][j]),branch=branch,
                          tick=index,file=str(p.relative_to(base)),max_height_while_grasped_m=peak)
        failures.append(item)
    assert len(failures)==len(rows)-outcome["groups"]["all"]["oracle"]
    counts=Counter(f["stage"] for f in failures)
    evidence=dict(starts=len(rows),no_successful_timing=len(failures),counts=counts,cases=failures,
        definition="Furthest measured state reached on any of the three native branches. A held lift is bilateral grasp with the reference target 25 mm above its initial height. Full goal is the complete native instruction. The reference target is one object on multi-step tasks.")
    (root/"failure_stages.json").write_text(json.dumps(evidence,indent=2)+"\n")
    fig=plt.figure(figsize=(10,7),facecolor="white");green="#176c56";ink="#1c3239"
    fig.text(.05,.935,"Where did all three timings fail?",fontsize=23,color=ink,weight="bold")
    fig.text(.05,.875,f"Of {len(rows)} matched starts, {len(failures)} missed the full goal with early retry, late retry and continued carry.",fontsize=11,color=ink)
    ax=fig.add_axes([.35,.59,.56,.22]);ys=range(4)
    ax.barh(ys,[counts[s] for s in STAGES],color=["#aebbb5","#848e83","#588b7b",green])
    ax.set_yticks(list(ys),STAGES);ax.set_ylim(3.5,-.5);ax.set_xlim(0,max(counts.values())+3);ax.set_xticks([])
    ax.spines[:].set_visible(False);ax.tick_params(length=0)
    for i,s in enumerate(STAGES):ax.text(counts[s]+.35,i,str(counts[s]),va="center",fontsize=12,weight="bold",color=ink)
    for ix,stage in enumerate((STAGES[1],STAGES[3])):
        records=[v for v in failures if v["stage"]==stage]
        sample=min(records,key=lambda v:hashlib.sha256(v["id"].encode()).hexdigest())
        x0=.055+.48*ix
        with np.load(base/sample["file"]) as z:
            times=z["frames"];k=int(np.abs(times-sample["tick"]).argmin())
            im=z["rgb"][k];finish=z["rgb"][-1]
            for j,(pix,label) in enumerate(((im,"Near "+("contact" if ix==0 else "peak held height")+f" · t={times[k]}"),(finish,f"Last recorded · t={times[-1]}"))):
                ax=fig.add_axes([x0+j*.218,.16,.194,.195]);ax.imshow(pix);ax.axis("off");ax.set_title(label,fontsize=9,loc="center")
        fig.text(x0,.495,stage,fontsize=12,weight="bold",color=green)
        import textwrap
        fig.text(x0,.413,"\n".join(textwrap.wrap(sample["instruction"].capitalize(),45)),fontsize=9,color=ink)
        fig.text(x0,.105,f"Layout {sample['layout']} · {sample['mode'].replace('_',' ')} · {sample['branch']}",fontsize=9,color=ink)
    fig.text(.055,.034,"Count each physical start once, at the furthest interaction recorded across its three branches. The video archive contains every alternative.",fontsize=8.5,color="#52666a")
    out=study/"reader"
    for ext in ("png","pdf"):fig.savefig(out/f"timing-failures.{ext}",dpi=155)
    plt.close(fig)
    return counts


if __name__=="__main__":print(build(Path(sys.argv[1])))

