"""Offline reader showing unstaged and displaced layouts with the original same-task reference."""
import argparse,base64,io,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"continuity_reference"))
from viewer import LABEL,point,embed,table
from analyze import loadjson


def report(root):
    r=loadjson(root/"results.json");p=loadjson(root/"protocol.json");prior=root.parent/"continuity_reference";db={}
    if not (prior/"protocol.json").exists():prior=root/"frozen_reference"
    cases={v["suite"]+"_"+str(v["task"]):v for v in p["cases"]};loc={(v["scene"],v["layout"]):v for v in r["localization"]};valid={(v["scene"],v["layout"]):v for v in r["physical_resets"]}
    for v in r["episodes"]:
        s=v["scene"];l=v["layout"];k=s+"_"+l;m=v["mode"];c=cases[v["task"]];z=loc[s,l];physics=valid[s,l]
        with np.load(root/"native"/(s+"_"+m+"_"+l+".npz")) as f:
            ticks=f["frames"];rgb=f["rgb"];ix=f["object_names"].tolist().index(c["target"]);gr=f["grasp"][:,ix];lift=gr&(f["rise"][:,ix]>=.025)
            if k not in db:
                with np.load(prior/"refs"/(v["task"]+".npz")) as src:
                    q=src["img"].copy();mask=src["mask"];q[mask&~binary_erosion(mask,iterations=2)]=[252,196,58];q=Image.fromarray(q);point(q,z["source_uv"])
                im=Image.fromarray(rgb[0]).resize((256,256));point(im,z["pred_uv"])
                db[k]=dict(task=c["instruction"],group=v["group"],layout=l,source=embed(q),initial=embed(im),err=round(z["visual_mm"],1),zero=round(z["zero_mm"],1),
                           physical=physics["feasible"],real=np.round(physics["delta_mm"],1).tolist(),modes={})
            db[k]["modes"][m]=dict(t=ticks.tolist(),img=[embed(x) for x in rgb],end=int(ticks[-1]),goal=v["goal"],
                     events=[[bool(f["finger"][int(t),ix].any()),bool(gr[int(t)]),bool(lift[int(t)])] for t in ticks])
    groups={"all":"All references","familiar":"Familiar ACT names","heldout":"Held-out ACT names"}
    sts=table(["Cohort","Layout","Control","Starts","Target contact","Grasp","Held lift","Placement","Task complete"],[
        [v,l,LABEL[m],*[r["groups"][g+"/"+l+"/"+m][k] for k in ("n","touch","grasp","lift","place","goal")]]
        for g,v in groups.items() for l in ("sham","moved") for m in LABEL])
    contrasts=table(["Cohort","Layout","Contrast","Lift gains / losses","Task gains / losses"],[
        [v,l,"RGB shift vs "+LABEL[b],*[" / ".join(map(str,r["paired"][g+"/"+l+"/visual_vs_"+b][k])) for k in ("lift","goal")]]
        for g,v in groups.items() for l in ("sham","moved") for b in ("unshifted","replay")])
    retained={k:v for k,v in r["eligible"].items() if v};fail=[v for v in r["physical_resets"] if v["layout"]!="sham" and not v["feasible"]]
    bad=[v for v in r["localization"] if v["visual_mm"]>=50];snippet="; ".join(f'{v["scene"]} {v["layout"]} ({v["visual_mm"]:.0f} mm)' for v in bad)
    prog=r["groups"];names=list(LABEL);counts=lambda k:", ".join(f"{LABEL[m]} {prog[k+'/'+m]['goal']}/{prog[k+'/'+m]['n']}" for m in names)
    lead="On displaced targets from the ACT-held-out instructions, completed tasks by condition were "+counts("heldout/moved")+". On the same tasks with sham handling they were "+counts("heldout/sham")+"."
    qc=f"{len(retained)}/{len(r['eligible'])} task identities passed a two-direction source-side check. {len(fail)} of {2*len(retained)} moved test scenes violated at least one original physical tolerance. Every attempted start remains in the main counts. "
    qc+="Estimated target position was at least 50 mm wrong in "+str(len(bad))+" layouts"+(": "+snippet if bad else "")+"."
    html=Path(__file__).with_name("viewer.html").read_text()
    for a,b in {"LEAD":lead,"TOTALS":sts,"PAIRS":contrasts,"QC":qc,"DATA":json.dumps(db,separators=(",",":")),"LABEL":json.dumps(LABEL)}.items():html=html.replace("@@"+a+"@@",b)
    (root/"index.html").write_text(html)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("root",type=Path);report(a.parse_args().root)
