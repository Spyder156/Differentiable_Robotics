"""Build an offline research reader from actual native recordings and train-only PCA fits."""
from pathlib import Path
import argparse, json
import numpy as np
from PIL import Image
from measure import score


def writejs(path,var,obj):
    path.write_text("window."+var+"="+json.dumps(obj,separators=(",",":"))+";\n")


def coords(x,p):
    return np.round((x.astype("f")-p["mean"])@p["basis"],3).tolist()


def trace(root,page,row):
    name=Path(row["file"]).stem;data=page/"traces"/(name+".js");sheet=page/"frames"/(name+".webp")
    ax=root/"axes"/(row["tag"]+".npz")
    if not ax.exists()or not (root/"axes/camera.npz").exists():return False
    if data.exists()and sheet.exists():return True
    with np.load(root/"native"/row["file"]) as f,np.load(ax) as ap,np.load(root/"axes/camera.npz")as cp:
        rgb=f["rgb"];n=len(rgb);w,h=rgb.shape[2],rgb.shape[1];cols=8
        tile=Image.new("RGB",(cols*w,((n+cols-1)//cols)*h))
        for j,im in enumerate(rgb):tile.paste(Image.fromarray(im),((j%cols)*w,(j//cols)*h))
        tile.save(sheet,format="WEBP",quality=77,method=3)
        terms=f["terminals"];touch=f["finger"][:,terms].any((1,2));held=(f["grasp"][:,terms]&(f["rise"][:,terms]>=.025)).any(1)
        hit=np.argmax(np.abs(f["a"][:,:6]),axis=1)
        m=dict(frames=f["frames"].tolist(),cols=cols,width=w,height=h,launch=f["launch"].tolist(),
               raw=coords(f["z"],cp),mixed=coords(f["memory"][:,-1],ap),window=coords(f["memory"],ap),
               fraction=[np.round(cp["fraction"],3).tolist(),np.round(ap["fraction"],3).tolist()],jaw=(f["a"][:,6]>0).astype(int).tolist(),
               touch=touch.astype(int).tolist(),held=held.astype(int).tolist(),q=np.round(f["q"][:,:3],4).tolist(),
               progress=f["clauses"].astype(int).tolist(),action=np.round(f["a"],3).tolist())
    data.write_text("window.traces["+json.dumps(name)+"]="+json.dumps(m,separators=(",",":"))+";")
    return True


def architecture(root,page,row):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
    with np.load(root/"native"/row["file"]) as f:rgb=f["rgb"];ticks=f["frames"];work=rgb[min(3,len(rgb)-1)];last=rgb[-1]
    fig,ax=plt.subplots(figsize=(14,5.3));fig.patch.set_facecolor("#fbfaf6");ax.set_facecolor("#fbfaf6");ax.set_xlim(0,14);ax.set_ylim(0,5);ax.axis("off")
    ink="#202d35";muted="#536773";accent="#28736b"
    def title(x,y,s):ax.text(x,y,s,color=ink,fontsize=11,weight="bold",va="top",fontfamily="DejaVu Sans")
    def txt(x,y,s):ax.text(x,y,s,color=muted,fontsize=8.9,va="top",linespacing=1.4)
    def arrow(x,y,xx,yy):ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle="-|>",mutation_scale=14,lw=1.3,color=accent))
    def box(x,y,w,h):ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.07,rounding_size=.08",lw=.85,edgecolor="#90aaa7",facecolor="#fffefb"))
    box(.15,.95,2.25,3.35);title(.28,4.1,"Observed history");ax.imshow(work,extent=(.35,1.7,2.05,3.4),zorder=3)
    for j in range(1,4):
        ax.plot([.35+j*1.35/4]*2,[2.05,3.4],lw=.5,color="#f6fff8",zorder=4);ax.plot([.35,1.7],[2.05+j*1.35/4]*2,lw=.5,color="#f6fff8",zorder=4)
    txt(.28,1.86,"Exterior RGB at t−11…t\nMeasured pose and fingers\nLast applied action, time")
    box(2.95,1.0,2.2,3.3);title(3.1,4.1,"Frozen INERTIA");txt(3.12,3.55,"One global visual vector\n+ 16 local spatial cells\n= 2,304 values per frame")
    txt(3.12,2.35,"Instruction queries read\nthe local cells; measured\nrobot state enters at\nevery observed frame.")
    box(5.75,.95,2.55,3.35);title(5.9,4.1,"Trained temporal mixer")
    for k in range(4):
        for j in range(4):
            ax.add_patch(Rectangle((5.95+j*.14,3.15-k*.14),.12,.12,color=accent if j<=k else "#e4ebe8"));ax.add_patch(Rectangle((7.1+j*.14,3.15-k*.14),.12,.12,color=accent))
    txt(5.92,2.60,"Causal           Observed window");txt(5.92,2.13,"12 enriched 192-D tokens.\nA GRU uses the same inputs.\nOther fits add patch tracking\nand future-state objectives.")
    box(8.9,1.0,2.3,3.3);title(9.04,4.1,"ACT sequence decoder");txt(9.05,3.55,"20 action queries attend\nto the enriched visual path.\nEach control has arm delta\n(6D) and gripper (1D).")
    for i in range(10):ax.add_patch(Rectangle((9.06+i*.18,1.70),.14,.36,color=accent if i<5 else "#d2dfdd"))
    txt(9.04,1.46,"Execute the first 10 controls.")
    box(11.76,.95,2.05,3.35);title(11.88,4.1,"Physical evaluation");ax.imshow(last,extent=(11.93,13.15,2.05,3.28),zorder=3);txt(11.88,1.86,"Native task completion\nNamed contact and grasp\n25 mm held target lift")
    for u,v in ((2.48,2.90),(5.25,5.67),(8.4,8.83),(11.29,11.69)):arrow(u,2.65,v,2.65)
    ax.text(.15,.55,"Shared primary experiment: fresh physical reset for every policy, identical 10-control cadence, no future observation available at execution.",color=muted,fontsize=10)
    fig.savefig(page/"architecture.png",dpi=170,bbox_inches="tight",pad_inches=.14);fig.savefig(page/"architecture.pdf",bbox_inches="tight",pad_inches=.14);plt.close(fig)


def build(root):
    page=root/"site";page.mkdir(exist_ok=True)
    for folder in ("frames","traces"):(page/folder).mkdir(exist_ok=True)
    outcome=score(root,partial=True);rows=json.loads((root/"rows.json").read_text());available=[r for r in rows if trace(root,page,r)]
    if available and not (page/"architecture.png").exists():architecture(root,page,available[0])
    slim=[{k:r[k]for k in ("file","suite","task","init","seed","kind","tag","instruction","exposure","success","steps","calls","first_lift","first_contact","first_grasp","first_close","subject_names")}for r in available]
    writejs(page/"records.js","records",slim);writejs(page/"scores.js","scores",outcome)
    ablations={p.stem:json.loads(p.read_text())for p in (root/"offline").glob("*.json")}
    writejs(page/"demo.js","demonstrations",ablations)
    fits={p.stem:json.loads(p.read_text())for p in (root/"models").glob("*.json")}
    writejs(page/"fits.js","fits",fits)
    studies={}
    for name,relative in (("camera","camera_study/scores.json"),("fragments","fragments/scores.json"),("revision","revision/scores.json"),("coverage","coverage/scores.json"),("regional","contrast/scores.json")):
        source=root/relative
        if source.exists():
            data=json.loads(source.read_text());studies[name]={k:data[k]for k in ("observed","expected","required","complete","score","groups")if k in data}
    calibrations={p.stem:json.loads(p.read_text())for p in (root/"revision/calibration").glob("*.json")}
    dimensions={p.stem:json.loads(p.read_text())for p in (root/"spectrum").glob("*.json")}
    frame_spectra=root/"contrast/paired_camera/spectrum.json"
    physical=json.loads(frame_spectra.read_text()) if frame_spectra.exists() else {}
    writejs(page/"additional.js","supplementary",{"studies":studies,"revision_calibration":calibrations,"source_dimensions":dimensions,"motion_dimensions":physical})
    code=Path(__file__).parent
    for name in ("reader.html","reader.js","reader.css"):(page/("index.html" if name=="reader.html"else name)).write_bytes((code/name).read_bytes())
    print(str(page/"index.html"),len(available),"camera replays, native rows",outcome["observed"],"/",outcome["expected"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);build(p.parse_args().root)
