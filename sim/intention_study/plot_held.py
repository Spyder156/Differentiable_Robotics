"""Plot true paired success differences only when both physical rollout panels are complete."""
import json
import os
from pathlib import Path


ROWS = [
    ("5400_geo_minus_fixed_command_pooled", "Geometric vs fixed timing · queued motor"),
    ("5400_geo_minus_fixed_intent_pooled", "Geometric vs fixed timing · live intention"),
    ("5400_intent_minus_command_geo_pooled", "Live intention vs queue · geometric timing"),
    ("chunk_minus_frame_pooled", "Equal chunk vs equal frame loss · same openings"),
    ("pg_minus_bc_pooled", "Terminal reward vs imitation · fixed timing"),
    ("direct_command_fixed_minus_warm", "Fitted queue vs starting motor · one seed"),
    ("direct_intent_minus_command_fixed", "Direct live intention vs queue · one seed"),
    ("confirm_removed_minus_normal_pooled", "Remove vs retain previous command · replication"),
]


def plot(root, contrast):
    rows=[]
    for key,label in ROWS:
        result=contrast.get(key,{}).get("groups",{}).get("all")
        if result:
            rows.append((label,result["risk_difference"],result["percentile_95"],result["paired"]))
    if not rows:
        return False
    signature=json.dumps(rows)
    receipt=root/"native/chart-input.json"
    if (root/"native/held-effects.png").exists() and receipt.exists() and receipt.read_text()==signature:
        return True
    os.environ.setdefault("MPLCONFIGDIR","/tmp/aktok-intention-figures")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(10.5,1.6+len(rows)*.49),layout="constrained")
    FigureCanvasAgg(fig)
    ax=fig.subplots()
    fig.set_facecolor("#faf9f4");ax.set_facecolor("#faf9f4")
    for i,(_,d,(lo,hi),_) in enumerate(rows):
        color="#287756" if lo>0 else "#a74840" if hi<0 else "#977128"
        ax.plot([100*lo,100*hi],[i,i],color=color,lw=2.4,solid_capstyle="round")
        ax.scatter([100*d],[i],s=58,color=color,zorder=2)
    ax.set_yticks(range(len(rows)),[f"{label}  ({n} pairs)" for label,_,_,n in rows],fontsize=9)
    ax.set_ylim(len(rows)-.45,-.55);ax.axvline(0,color="#444944",lw=1)
    ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
    ax.set_xlabel("Change in official LIBERO task success (percentage points)")
    ax.set_title("What changed autonomous task completion?",loc="left",pad=12,weight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    for ext in ("png","pdf"):
        tmp=root/"native"/f"held-effects.part.{ext}"
        fig.savefig(tmp,dpi=175,facecolor=fig.get_facecolor())
        tmp.replace(root/"native"/f"held-effects.{ext}")
    receipt.write_text(signature)
    return True
