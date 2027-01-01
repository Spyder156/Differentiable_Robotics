"""Publication figure for physical support and paired equal-offer effects."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from coverage_protocol import COVERAGE
from data import read


def figure():
    lock=read(COVERAGE/"models/weights_lock.json")
    s=read(COVERAGE/"summary.json")
    fig, axes=plt.subplots(1,2,figsize=(10,4.9),layout="constrained",gridspec_kw={"width_ratios":[1,1.3]})
    left,right=axes
    options=("extra_pass","refresh","arrival")
    labels=["Cached pass","Fresh query","Current-image revision"]
    colors=["#486c94","#b96331"]
    y=np.arange(3)
    for j,key in enumerate(("clean","shift")):
        src=lock["sources"]["fit"]["physical_strata"][key]
        benefit=[100*src["support"][o]["gains"]/src["paired_eligible"] for o in options]
        harm=[-100*src["support"][o]["losses"]/src["paired_eligible"] for o in options]
        pos=y+(.16 if j else -.16)
        left.barh(pos,benefit,.29,color=colors[j],label=f'{"Disturbed" if j else "Ordinary"} ({src["paired_eligible"]})')
        left.barh(pos,harm,.29,color=colors[j],alpha=.6)
    left.set(yticks=y,yticklabels=labels,xlabel="Harmed ←       Source starts (%)       → Rescued",title="Physical training signal")
    left.invert_yaxis();left.axvline(0,color="#45484a",lw=1);left.legend(loc="lower center",bbox_to_anchor=(.5,-.37),frameon=False,ncol=2,fontsize=8)
    panel=s["arrival_test"]
    for j,mode in enumerate(("latest","common_turn")):
        vals=[];bounds=[]
        for opt in options:
            m=panel["primary"][opt][mode]["mix_minus_clean"]
            vals.append(m["change"]*100)
            bounds.append(np.asarray(m["interval"])*100)
        pos=y+(.13 if j else -.13)
        right.hlines(pos,[b[0] for b in bounds],[b[1] for b in bounds],color=colors[j],lw=2)
        right.scatter(vals,pos,color=colors[j],s=35,label=("Latest state","Common-position turn")[j],zorder=2)
    right.set(yticks=y,yticklabels=labels,title=f"Equal-size mixed vs ordinary training · {panel['strict']} held starts",
              xlabel="Difference in task success (percentage points)")
    right.invert_yaxis();right.axvline(0,color="#45484a",lw=1,ls="--");right.legend(loc="lower center",bbox_to_anchor=(.5,-.37),frameon=False,ncol=2,fontsize=8)
    for a in axes:
        a.spines[["top","right","left"]].set_visible(False);a.tick_params(axis="y",length=0);a.grid(axis="x",alpha=.13)
    fig.suptitle("Choosing when to spend extra robot computation",fontsize=15)
    for ext in ("png","pdf"):
        fig.savefig(COVERAGE/("coverage-effects."+ext),dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    figure()
