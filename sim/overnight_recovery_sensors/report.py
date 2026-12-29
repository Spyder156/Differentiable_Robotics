"""Build an offline inspection page from the actual synchronized cameras and measured returns."""
import base64
import io
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image


def read(p):
    return json.loads(p.read_text())


def strip(images):
    h,w=images.shape[1:3]
    sheet=Image.new("RGB",(5*w,4*h))
    for t,frame in enumerate(images):sheet.paste(Image.fromarray(frame),(t%5*w,t//5*h))
    buf=io.BytesIO();sheet.save(buf,"WEBP",quality=86,method=3)
    return "data:image/webp;base64,"+base64.b64encode(buf.getvalue()).decode()


def plate(p,cases,source,stats):
    main=stats["replication/all"]["models"];keys=["exterior","wrist","fingers","exterior_wrist_fingers"]
    colors=["#57769c","#389580","#cf754d","#4c4a7c"]
    fig=plt.figure(figsize=(12,8),layout="constrained",facecolor="white")
    grid=fig.add_gridspec(2,2,height_ratios=[1.1,1])
    for col,metric,title in ((0,"goals","When each case requests recovery independently"),(1,"half_goals","Exactly 45 recovery requests")):
        ax=fig.add_subplot(grid[0,col]); x=np.arange(len(keys)); values=[main["mixer/"+k][metric]for k in keys]
        ax.bar(x,values,color=colors,width=.62)
        if metric=="goals":ax.axhline(24,color="#777",ls=":",label="Always carry (24)")
        else:ax.axhline(24.5,color="#777",ls=":",label="Blind within each cell (24.5 expected)")
        for j,v in enumerate(values):ax.text(j,v+.7,str(v),ha="center",weight="bold")
        ax.set_ylim(0,47);ax.set_xticks(x,["Exterior","Wrist","Fingers","All three"]);ax.set_ylabel("Completed goals / 90")
        ax.set_title(title,loc="left",fontsize=12,weight="bold");ax.legend(fontsize=9,frameon=False)
        ax.spines[["right","top"]].set_visible(False)
    pair=cases[0]
    sg=grid[1,:].subgridspec(2,5)
    for i,k in enumerate(("nominal","perturbed")):
        ob=source[pair[k]];ticks=ob["ticks"];images=ob["original"]
        for j,(view,t) in enumerate((("exterior",0),("exterior",19),("wrist",0),("wrist",19))):
            ax=fig.add_subplot(sg[i,j]);ax.imshow(images[view][t]);ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f"{view.capitalize()} · tick {ticks[t]}",fontsize=9)
            if j==0:ax.set_ylabel("Nominal" if i==0 else "Perturbed",fontsize=10)
        ax=fig.add_subplot(sg[i,4]);ax.axis("off")
        ax.text(0,.9,("Recovery helps" if ob["gain"]==1 else "Carrying helps")+f"\n\nActual goals\nCarry {ob['carry']}  ·  Retry {ob['retry']}\n\nWrist utility\n{ob['utility']['linear/wrist']:+.3f}",va="top",fontsize=10)
    fig.suptitle("Which sensors identify a useful recovery?",fontsize=18,weight="bold")
    fig.savefig(p/"sensor-comparison.png",dpi=160);fig.savefig(p/"sensor-comparison.pdf")
    plt.close(fig)


def build(base):
    root=base/"sensor_readout";out=root/"report";out.mkdir(exist_ok=True)
    stats=read(root/"scores.json")["groups"];old=read(base/"recovery_credit/goals.json")
    goals=old|read(base/"recovery_replication/native_goals.json")
    fit=read(root/"fits/predictions.json");index={k:i for i,k in enumerate(fit["rows"])}
    rows={r["id"]:r for r in read(root/"rows.json")};source={};pairs=[]
    for cohort in ("replication","original"):
        for pert,nom in sorted(stats[cohort+"/all"]["opposite_sibling_ids"],key=lambda p:(p[1],p[0])):
            info=rows[pert]
            pairs.append(dict(cohort=cohort,perturbed=pert,nominal=nom,instruction=info["instruction"],mode=info["mode"],init=info["initial"]))
            for key in (nom,pert):
                if key in source:continue
                path=base.parent/"evidence/recovery/prefix"/(key+".npz") if cohort=="original" else base/"recovery_replication/prefix"/(key+".npz")
                with np.load(path)as f:
                    t=int(f["decision"]);ix=np.flatnonzero((t-20<f["ticks"])&(f["ticks"]<=t))
                    both={k:f[n][ix] for k,n in (("exterior","rgb"),("wrist","wrist"))}
                    source[key]=dict(original=both,exterior=strip(both["exterior"]),wrist=strip(both["wrist"]),
                                     q=(f["q"][ix,-2:]*1000).tolist(),ticks=f["ticks"][ix].tolist())
                rec=source[key];rec["carry"]=goals[key]["carry"];rec["retry"]=goals[key]["decision"];rec["gain"]=rec["retry"]-rec["carry"]
                rec["utility"]={k:v[index[key]]for k,v in fit["scores"].items()if not k.startswith(("mixer11","mixer22","mixer33"))}
    plate(out,pairs,source,stats)
    for rec in source.values():del rec["original"]
    bundle=dict(stats=stats,pairs=pairs,observations=source)
    text=Path(__file__).with_name("reader.html").read_text().replace("__BUNDLE__",json.dumps(bundle,separators=(",",":")).replace("</","<\\/"))
    (out/"index.html").write_text(text)
    for name in ("scores.json","protocol.json","decision_lock.json"):shutil.copy(root/name,out/name)
    print(f"{len(pairs)} reversed sibling comparisons, {len(source)} distinct paired-camera histories",flush=True)


if __name__=="__main__":build(Path(sys.argv[1]))
