"""Show the same robot pixels and physical finite differences under different rendering densities."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def draw(root):
    base=root/"encoder_ablation/substep/render_scale"
    d=json.loads((base/"scores.json").read_text())
    source=d["registered_cases"][0]
    with np.load(base/(source+".npz")) as f:
        i=len(f["xyz"])//2
        native=f["native"]
        first=native[i]
        low=f["f256"][i]
        high=f["f896"][i]
        motion=abs(native[i+8].astype("f")-native[i-8].astype("f")).mean(-1)
        tiles=motion.reshape(7,32,7,32).mean((1,3))
        y,x=np.unravel_index(tiles.argmax(),tiles.shape)
        y,x=32*y,32*x
        delta=1000*np.linalg.norm(f["xyz"][i+1]-f["xyz"][i])
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig=plt.figure(figsize=(11,6),layout="constrained")
    gs=fig.add_gridspec(2,4,height_ratios=[1.1,1])
    for k,(title,im) in enumerate((("Exterior camera",first),("256-pixel render",low[y:y+32,x:x+32]/255),
                                     ("896-pixel render",high[y:y+32,x:x+32]/255),
                                     ("Pixel change between renders",np.abs(high-low)[y:y+32,x:x+32].max(-1)))):
        ax=fig.add_subplot(gs[0,k])
        if k==3:
            view=ax.imshow(im,cmap="magma",interpolation="nearest",vmin=0,vmax=15)
            fig.colorbar(view,ax=ax,shrink=.63,label="RGB levels")
        else:ax.imshow(im,interpolation="nearest")
        if k==0:ax.add_patch(Rectangle((x-.5,y-.5),32,32,fill=False,color="#00ffff",linewidth=1.7))
        ax.set_title(title,fontsize=10);ax.axis("off")
    ax=fig.add_subplot(gs[1,:2]);other=fig.add_subplot(gs[1,2:])
    groups=[("pixels","Input pixels","#55656c"),("dino","Raw DINO","#865cac"),("ordered","Temporal INERTIA","#007a73"),("static","Spatial and semantic","#aa5733")]
    for arm,label,color in groups:
        ax.plot([256,448,896],[d["summaries"][f"{arm}/f{size}"]["1"]["angle"] for size in (256,448,896)],marker="o",label=label,color=color)
    ax.set(xlabel="Render width before resizing to 224",ylabel="Mean 2 ms turn (degrees)",xticks=[256,448,896]);ax.grid(axis="y",alpha=.16)
    ax.legend(fontsize=8,ncol=2)
    for k,(arm,label,color) in enumerate(groups):
        v=d["contrasts"][arm+"/f896-f256/1"]
        vals=np.asarray(v["individual"])
        other.scatter(vals,np.full(len(vals),k)+np.linspace(-.11,.11,len(vals)),s=13,alpha=.48,color=color)
        other.plot(v["interval"],[k,k],color=color,linewidth=2)
        other.plot(v["mean_delta"],k,"D",color=color,ms=5)
    other.axvline(0,alpha=.4,color="black",linewidth=.8)
    other.set(yticks=range(len(groups)),yticklabels=[g[1] for g in groups],xlabel="Change in 2 ms turn, 896 minus 256 (degrees)")
    other.invert_yaxis();other.grid(axis="x",alpha=.16)
    fig.suptitle("How image formation changes measured visual geometry",fontsize=16)
    for ext in ("png","pdf"):
        fig.savefig(root/"reader"/("optical-sampling."+ext),dpi=155,bbox_inches="tight")
    plt.close(fig)
    print(source,i,f"hand displacement {delta:.4f} mm",flush=True)


if __name__=="__main__":
    draw(Path(sys.argv[1]))
