"""Draw the real source-projected token paths beside the cameras at their decision."""
import base64
import io
import json
import textwrap

import numpy as np
from PIL import Image


def render(payload,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    scientific=json.loads((out.parent/"scores.json").read_text())
    labels=("option_rescues","option_harms")
    picks=[next(e["id"] for e in scientific["examples"] if e["label"]==label) for label in labels]
    colors={"Frozen ACT":"#72848d","Signed-turn mixer":"#c75024","Direct mixer":"#196e6c"}
    fig=plt.figure(figsize=(14,8.4),facecolor="white")
    grid=fig.add_gridspec(2,3,left=.05,right=.99,top=.83,bottom=.115,wspace=.13,hspace=.27,
                          width_ratios=(1.10,1.75,1.38))
    fig.text(.05,.955,"What the timing mixer saw before an intervention",
             fontsize=21,weight="bold",color="#153139")
    fig.text(.05,.91,"Nine consecutive 192-dimensional robot observations, projected onto three source-fitted principal components.",
             fontsize=12,color="#40585b")
    fig.text(.05,.875,"Each path shows the first fitted seed. Each native decision uses the mean score from three fitted seeds.",fontsize=10,color="#40585b")
    details=[]
    for i,(rid,label) in enumerate(zip(picks,labels)):
        source=payload["rows"][rid];view=source["stages"]["early"];fam=view["families"]["learned_option"]
        outcome=next(r for r in scientific["rows"] if r["id"]==rid)
        colorspace=fig.add_subplot(grid[i,0]);frame=view["frames"][-1]
        read=lambda k: np.asarray(Image.open(io.BytesIO(base64.b64decode(payload["images"][k]))).convert("RGB"))
        colorspace.imshow(read(frame["image"][0]));colorspace.axis("off")
        colorspace.set_title("Exterior camera at decision",fontsize=11,loc="left",color="#243d43")
        close=colorspace.inset_axes([.61,.01,.38,.38]);close.imshow(read(frame["image"][1]));close.set_xticks([]);close.set_yticks([])
        for spine in close.spines.values():spine.set_color("white");spine.set_linewidth(1.4)
        colorspace.text(0,-.11,f"Tick {view['tick']}   ·   jaw {frame['jaw']:.1f} mm",
                        transform=colorspace.transAxes,fontsize=10,color="#344d50")
        ax=fig.add_subplot(grid[i,1],projection="3d");ax.view_init(elev=21,azim=-48)
        traces={"Frozen ACT":np.asarray(view["original"]),"Signed-turn mixer":np.asarray(fam["signed"]["xyz"]),"Direct mixer":np.asarray(fam["direct"]["xyz"])}
        for key,line in traces.items():
            ax.plot(*line.T,color=colors[key],lw=2,ls="--" if key=="Direct mixer" else "-",alpha=.95)
            ax.scatter(*line[0],s=28,facecolor="white",edgecolor=colors[key],linewidth=1.3)
            ax.scatter(*line[-1],s=30,color=colors[key])
        values=np.concatenate(list(traces.values()));center=(values.max(0)+values.min(0))/2;radius=max(np.ptp(values,axis=0))*.55
        for dimension,func in enumerate((ax.set_xlim,ax.set_ylim,ax.set_zlim)):
            func(center[dimension]-radius,center[dimension]+radius)
        ax.set_box_aspect((1,1,1));ax.set_xlabel("PC1",labelpad=1);ax.set_ylabel("PC2",labelpad=1);ax.set_zlabel("PC3",labelpad=1)
        ax.tick_params(labelsize=7,pad=-1)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis.set_major_locator(MaxNLocator(nbins=3))
        info=fig.add_subplot(grid[i,2]);info.axis("off")
        sample="Forced recovery helps" if label=="option_rescues" else "Forced recovery harms"
        info.text(0,.97,sample,fontsize=14,va="top",weight="bold",color="#193a3e")
        info.text(0,.83,textwrap.fill(source["instruction"],45),fontsize=11,va="top",color="#243a3c")
        info.text(0,.61,f"Layout {source['layout']}   ·   {source['mode'].replace('_',' ')}",fontsize=10,color="#506368")
        for dy,name in ((.46,"signed"),(.34,"direct")):
            score=fam[name]["ensemble"];info.text(0,dy,f"{name.title()} score {score:+.2f}    {'Invoke' if score>0 else 'Wait'}",
                color=colors["Signed-turn mixer" if name=="signed" else "Direct mixer"],fontsize=11,weight="bold")
        a=outcome["outcomes"]
        info.text(0,.14,"Whole goal with ordinary ACT     "+("reached" if a["carry"]["success"] else "missed"),fontsize=10)
        info.text(0,.04,"Whole goal with forced early option     "+("reached" if a["early_active"]["success"] else "missed"),fontsize=10)
        details.append(dict(id=rid,selection=label,stage="early",tick=view["tick"],source_projection=view["original"],
                            signed=fam["signed"],direct=fam["direct"],camera_hashes=frame["image"]))
    legend=[Line2D([0],[0],color=c,lw=2,ls="--" if name=="Direct mixer" else "-",label=name) for name,c in colors.items()]
    fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.48,.048),frameon=False,ncol=3)
    explained=sum(payload["variance"])
    fig.text(.05,.021,f"Open circles are the first observations. Filled circles are the decisions. All three paths share the same axes within a start. The displayed PCs explain {explained:.1f}% of source variance.",
             fontsize=9,color="#425559")
    for filetype in ("png","pdf"):fig.savefig(out/("two_real_turns."+filetype),dpi=150,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)
    (out/"two_real_turns.json").write_text(json.dumps(dict(motor_gate=payload["model_sha"],source_variance_pct=payload["variance"],
          selection="Deterministic illustrative forced-option gain/loss examples from scores.json; terminal efficacy uses every registered start.",rows=details),indent=2)+"\n")
