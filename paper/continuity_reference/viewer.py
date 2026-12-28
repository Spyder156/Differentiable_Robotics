"""Produce an offline, frame-synchronized reader with one-shot source and live target correspondence."""
import argparse,base64,io,json
from html import escape
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
from analyze import loadjson

LABEL={"parent":"Parent ACT","replay":"Exact reference replay","unshifted":"Robot feedback, zero shift","visual":"Robot feedback, RGB shift"}

def embed(im):
    im=Image.fromarray(im) if isinstance(im,np.ndarray) else im
    b=io.BytesIO();im.save(b,format="JPEG",quality=76);return base64.b64encode(b.getvalue()).decode()

def point(im,uv):
    d=ImageDraw.Draw(im);x,y=uv;r=5
    d.ellipse((x-r,y-r,x+r,y+r),outline=(253,202,54),width=2)
    d.line((x-r-3,y,x+r+3,y),fill=(253,202,54));d.line((x,y-r-3,x,y+r+3),fill=(253,202,54))

def table(cols,rows):
    return "<table><thead><tr>"+"".join("<th>"+escape(i)+"</th>" for i in cols)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+escape(str(k))+"</td>" for k in v)+"</tr>" for v in rows)+"</tbody></table>"

def report(root):
    R=loadjson(root/"results.json");val=loadjson(root/"validation.json");p=loadjson(root/"protocol.json")
    groups={"familiar":"Familiar to ACT","heldout":"Held out from ACT","all":"All starts"}
    tasks={c["suite"]+"_"+str(c["task"]):c for c in p["cases"]};locs={v["scene"]:v for v in R["localization"]};db={}
    for row in R["episodes"]:
        tag=row["task"];sid=row["scene"];m=row["mode"];c=tasks[tag];loc=locs[sid]
        with np.load(root/"native"/(sid+"_"+m+".npz")) as f:
            frames=f["frames"];rgb=f["rgb"];sub=f["object_names"].tolist().index(c["target"]);gr=f["grasp"][:,sub];h=gr&(f["rise"][:,sub]>=.025)
            entry=dict(t=frames.tolist(),img=[embed(x) for x in rgb],events=[[bool(f["finger"][int(t),sub].any()),bool(gr[int(t)]),bool(h[int(t)])] for t in frames],goal=row["goal"],lift=row["lift"],end=int(frames[-1]))
            if sid not in db:
                with np.load(root/"refs"/(tag+".npz")) as s:
                    a=s["img"].copy();mask=s["mask"];a[mask&~binary_erosion(mask,iterations=2)]=[252,196,58]
                    thumb=Image.fromarray(a);point(thumb,loc["source_uv"])
                current=Image.fromarray(rgb[0]).resize((256,256));point(current,loc["pred_uv"])
                db[sid]=dict(task=c["instruction"],target=c["target"],group=row["group"],reference=c["source"],source=embed(thumb),initial=embed(current),
                             err=round(loc["visual_mm"],1),zero=round(loc["zero_mm"],1),pred=[round(k,1) for k in loc["prediction_mm"]],modes={})
            db[sid]["modes"][m]=entry
    stats=table(["Condition","Cohort","Starts","Target touch","Bilateral grasp","Held lift ≥25 mm","Placement clause","Complete task"],[
        [LABEL[m],g,R["groups"][k+"/"+m]["n"],*[R["groups"][k+"/"+m][s] for s in ("touch","grasp","lift","place","goal")]] for k,g in groups.items() for m in LABEL])
    rows=[]
    for k,g in groups.items():
        for a,b in (("visual","unshifted"),("visual","replay"),("visual","parent")):
            x=R["paired"][k+"/"+a+"_vs_"+b];u=x["goal_cluster95_pp"]
            rows.append([g,LABEL[a]+" vs "+LABEL[b],*[" / ".join(map(str,x[z])) for z in ("lift","goal")],f"{u[0]:.1f} to {u[1]:.1f} pp"])
    contrast=table(["Cohort","Matched starts","Lift gains / losses","Task gains / losses","Task-group bootstrap 95% range on task difference"],rows)
    a=R["groups"]["heldout/visual"];b=R["groups"]["heldout/unshifted"];c=R["groups"]["heldout/replay"];d=R["groups"]["heldout/parent"]
    lead=f"On eight starts across four instructions held out from the parent ACT, one visually shifted demonstration produced {a['lift']} true object lifts and {a['goal']} task completions. The same demonstration follower with zero image displacement produced {b['lift']} lifts and {b['goal']} completions. Exact command replay produced {c['lift']} lifts and {c['goal']} completions. The original ACT produced {d['lift']} lifts and {d['goal']} completions."
    l=R["median_localization"]["all"];vmax=max(z['visual_error_mm'] for z in val['cases'])
    exp=f"Across 18 independent calibration starts, the visual estimate reduced median target location error from {val['zero_error_mm']:.1f} to {val['visual_error_mm']:.1f} mm. The largest individual error was {vmax:.1f} mm. Across the 18 prospective starts, median error was {l['zero_mm']:.1f} mm with zero shift and {l['visual_mm']:.1f} mm with the image."
    body=Path(__file__).with_name("viewer.html").read_text()
    for k,v in {"LEAD":lead,"STATS":stats,"PAIRS":contrast,"LOC":exp,"DATA":json.dumps(db,separators=(",",":")),"LABEL":json.dumps(LABEL)}.items():body=body.replace("@@"+k+"@@",v)
    (root/"index.html").write_text(body)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("root",type=Path);report(a.parse_args().root)
