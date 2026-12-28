"""Create a portable same-camera trajectory viewer for the matched ACT/encoder study."""
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image
from report import run


def build(root):
    page=root/"site";page.mkdir(exist_ok=True);(page/"frames").mkdir(exist_ok=True)
    state=run(root,partial=True)
    data={};study=root/"paired_camera"
    summary=json.loads((study/"summary.json").read_text())if(study/"summary.json").exists()else{}
    for p in sorted(study.glob("*_drawing.npz")):
        name=p.stem.replace("_drawing","")
        with np.load(p)as f:
            imgs=f["rgb"];h,w=imgs.shape[1:3];cols=12;pic=page/"frames"/(name+".webp")
            if not pic.exists():
                atlas=Image.new("RGB",(w*cols,h*((len(imgs)+cols-1)//cols)))
                for i,im in enumerate(imgs):atlas.paste(Image.fromarray(im),((i%cols)*w,(i//cols)*h))
                atlas.save(pic,format="WEBP",quality=76,method=3)
            rec={key:np.round(f[key],3).tolist()for key in ("full_raw","full_ema","full_v1c","compact_raw","compact_ema","compact_v1c","full_raw_variance","full_v1c_variance","compact_raw_variance","compact_v1c_variance")}
            trajectory=study/(name+".npz")
            if trajectory.exists():
                with np.load(trajectory) as original:
                    for space in ("full","compact"):
                        x=original[space+"_ema"].astype("f");x-=x.mean(0)
                        projected=f[space+"_ema"].astype("f");projected-=projected.mean(0)
                        rec[space+"_ema_variance"]=(np.square(projected).sum(0)/np.square(x).sum()).tolist()
            rec.update(ticks=f["ticks"].tolist(),jaw=(f["a"][:,6]>0).astype(int).tolist(),contact=f["contact"].astype(int).tolist(),
                       held=f["lift"].astype(int).tolist(),width=w,height=h,cols=cols,success=bool(f["success"]),case=name,
                       exact=int(f["front_exact"].sum()),qexact=int(f["q_exact"].sum()),steps=len(f["a"]),measurements=summary.get(name,{}))
            data[name]=rec
    shifts=json.loads((study/"subpixel.json").read_text())if(study/"subpixel.json").exists()else{}
    precision=study/"precision"/"summary.json";arithmetic=json.loads(precision.read_text()) if precision.exists() else {}
    p=page/"data.js";temp=p.with_suffix(".part");temp.write_text("window.study="+json.dumps(dict(scores=state,paths=data,shifts=shifts,arithmetic=arithmetic),separators=(",",":"))+";");temp.replace(p)
    source=Path(__file__).parent
    for src,dst in (("regional.html","index.html"),("regional.js","regional.js"),("regional.css","regional.css")):(page/dst).write_bytes((source/src).read_bytes())
    if data and not (page/"same_frame_geometry.pdf").exists():figure(page,data,study)
    print(page/"index.html",len(data),"synchronized camera trajectories, native",state["observed"],"/",state["expected"])


def figure(page,data,study):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    name=next(iter(data));r=data[name];fn=study/(name+"_drawing.npz")
    with np.load(fn)as v:images=v["rgb"];ticks=v["ticks"]
    fig=plt.figure(figsize=(13,7));g=fig.add_gridspec(2,6,height_ratios=[1,1.9],hspace=.17,wspace=.12)
    for i,j in enumerate(np.linspace(0,len(images)-1,6).round().astype(int)):
        ax=fig.add_subplot(g[0,i]);ax.imshow(images[j]);ax.set_title("Control "+str(ticks[j]),fontsize=9);ax.axis("off")
    for i,(key,title)in enumerate((("raw","Raw DINO"),("ema","Causal EMA-DINO"),("v1c","INERTIA"))):
        ax=fig.add_subplot(g[1,2*i:2*i+2],projection="3d");coords=np.asarray(r["full_"+key]);h=coords.shape[0]
        for j in range(h-1):ax.plot(*coords[j:j+2].T,color=plt.cm.viridis(j/max(h-1,1)),lw=.75)
        ax.scatter(*coords[0],s=21,color="#40546b");ax.scatter(*coords[-1],s=24,color="#be6a31");ax.view_init(26,-55);ax.set_title(title,fontsize=12)
        ax.set_xlabel("PC1");ax.set_ylabel("PC2");ax.set_zlabel("PC3");ax.tick_params(labelsize=7)
        if key in ("raw","ema"):
            xr=np.asarray(r["full_raw"]);xe=np.asarray(r["full_ema"]);both=np.concatenate([xr,xe])
            for func,col in ((ax.set_xlim,0),(ax.set_ylim,1),(ax.set_zlim,2)):func(both[:,col].min(),both[:,col].max())
    fig.suptitle("One physical trajectory observed by three camera representations",fontsize=16,y=.99)
    fig.text(.05,.03,"DINO and its causal moving average share axes and limits. INERTIA has an independently fitted basis. Colour advances with actual control time. "+name.replace("_"," "),fontsize=9)
    fig.savefig(page/"same_frame_geometry.png",dpi=160,bbox_inches="tight");fig.savefig(page/"same_frame_geometry.pdf",bbox_inches="tight");plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();build(a.root)
