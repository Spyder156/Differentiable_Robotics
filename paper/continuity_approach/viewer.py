"""Render real paired native camera recordings and measured object/hand trajectories."""
import argparse,base64,io,json
from pathlib import Path
from html import escape
import numpy as np
from PIL import Image

NAMES={"parent":"Original ACT","close":"Timed close","xyz":"Target XYZ","xyz_close":"Target XYZ + timed close","rotated_close":"Rotated XYZ + timed close"}
def table(h,rs):
    return "<table><thead><tr>"+"".join("<th>"+escape(x)+"</th>" for x in h)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+escape(str(v))+"</td>" for v in row)+"</tr>" for row in rs)+"</tbody></table>"

def imgpack(frames):
    out=[]
    for im in frames:
        buf=io.BytesIO();Image.fromarray(im).save(buf,format="JPEG",quality=72);out.append(base64.b64encode(buf.getvalue()).decode())
    return out

def spans(mask):
    e=np.flatnonzero(np.diff(np.r_[False,mask,False]));return [[int(a),int(b)] for a,b in zip(e[::2],e[1::2])]

def build(r):
    d=json.loads((r/"results.json").read_text());p=json.loads((r/"protocol.json").read_text());ref=json.loads((r/"reference.json").read_text())
    groups={"familiar":"5 familiar placements","all_heldout":"6 held-out tasks"}
    t=table(["Native task group","Control","Touch","Grasp","Held lift ≥25 mm","Official place","Full goal","At closure, median error to grasp point"],[
        [caption,label,*[d["total"][group+"/"+m][k] for k in ("contact","grasp","lift","place","goal")],
          ("%.1f mm"%d["total"][group+"/"+m]["median_wrist_template_at_close_mm"]) if d["total"][group+"/"+m]["median_wrist_template_at_close_mm"] is not None else "n/a"]
        for group,caption in groups.items() for m,label in NAMES.items()])
    comp=table(["Matched inputs","Control comparison","Grasp gains / losses","Held-lift gains / losses","Task gains / losses"],[
        [caption,NAMES[a]+" vs "+NAMES[b],*[str(d["effects"][g+"/"+a+"_vs_"+b][k]["gained"])+" / "+str(d["effects"][g+"/"+a+"_vs_"+b][k]["lost"]) for k in ("grasp","lift","goal")]]
        for g,caption in groups.items() for a,b in (("close","parent"),("xyz","parent"),("xyz_close","parent"),("xyz_close","close"),("xyz_close","xyz"),("xyz_close","rotated_close"))])
    scenes={}
    for row in d["records"]:
        key=row["case"];m=row["mode"]
        with np.load(r/"native"/(key+"_"+m+".npz")) as f:
            sub=int(f["terminals"][0]);T=int(f["steps"]);ts=np.unique(np.r_[np.arange(0,T,4),T-1]);ticks=f["frames"];gr=f["grasp"][:,sub]
            events=[spans(f["applied"][:,6]>.5),spans(f["finger"][:,sub].any(1)),spans(gr),spans(gr&(f["rise"][:,sub]>=.025)),spans(f["clauses"].all(1))]
            source=next(c for c in d["checks"] if c["case"]==key)
            scenes.setdefault(key,{})[m]=dict(n=T,name=str(f["instruction"]),subject=row["target"],frames=ticks.tolist(),jpg=imgpack(f["rgb"]),goal=row["goal"],
                ts=ts.tolist(),hand=f["q"][ts,:3].round(4).tolist(),target=f["grasp_point"][ts].round(4).tolist(),object=f["object_pose"][ts,:3].round(4).tolist(),
                events=events,start=source["onset"],on=(m!="parent"),touch=row["first_touch"],grasp=row["first_grasp"],lift=row["first_lift"])
    # Never present privileged test-task pose as an observation used by the deployable actor.
    cm=d["total"]["all_heldout/xyz_close"];base=d["total"]["all_heldout/parent"];sh=d["total"]["all_heldout/rotated_close"]
    intro=f"The ordinary ACT grasped the intended object in {base['grasp']}/6 held-out tasks and completed {base['goal']}. Guiding the hand to an independently measured grasp point and timing closure produced {cm['grasp']} target grasps, {cm['lift']} held lifts, {cm['place']} placements and {cm['goal']} complete tasks. A magnitude-matched sideways command produced {sh['grasp']} grasps and {sh['goal']} complete tasks."
    names=json.dumps(NAMES);counts=sum(x["original_direction_matched_ticks"] for x in d["checks"])
    h=Path(__file__).with_name("viewer.html").read_text()
    for k,v in {"INTRO":intro,"STAGES":t,"COMPARE":comp,"DATA":json.dumps(scenes,separators=(",",":")),"NAMES":names,
        "AUDIT":f"All {len(d['checks'])} physical scenes matched the initial simulator and camera fingerprint across five controllers. {sum(c['prewindow_all'] for c in d['checks'])}/{len(d['checks'])} reproduced all arm commands, target/object and robot-state prefixes through the intervention. The spatial sham rotated exactly {counts} common XYZ commands by 90°, preserving each Euclidean magnitude and its original vertical component. The sham tail beyond the available reference comprised {sum(c['extended_sham_tail'] for c in d['checks'])} controls.",
        "REFERENCES":f"Eight object-specific offsets were calibrated from {len(ref['references'])} actual independent native grasps that went on to lift the intended object by at least 25 mm. The held-out ACT could not access these offsets, the true object label or its measured pose in ordinary deployment."}.items():
        h=h.replace("@@"+k+"@@",v)
    (r/"index.html").write_text(h)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("root",type=Path);build(a.parse_args().root)
