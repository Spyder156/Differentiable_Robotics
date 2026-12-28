"""Build a standalone native scene reader, using measured robot and target positions."""
import argparse,base64,csv,io,json
from collections import defaultdict
from html import escape
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps


def table(headers,rows):
    return "<table><thead><tr>"+"".join("<th>"+escape(str(x))+"</th>" for x in headers)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+escape(str(v))+"</td>" for v in row)+"</tr>" for row in rows)+"</tbody></table>"


def pictures(path):
    with np.load(path) as z:
        im=z["rgb"][0]
        b=io.BytesIO();Image.fromarray(im).save(b,format="JPEG",quality=83)
        return base64.b64encode(b.getvalue()).decode()


def build(h):
    r=h/"continuity_acquisition";d=json.loads((r/"summary.json").read_text())
    rows=json.loads((r/"per_trial.json").read_text());norm=[x for x in rows if x["variant"]=="normal"]
    src={v["key"]:h/v["source"] for v in json.loads((r/"protocol.json").read_text())["files"]}
    src.update({v["key"]:h/v["src"] for v in json.loads((r/"original_protocol.json").read_text())["records"]})
    thumb={k:pictures(p) for k,p in src.items()};data={}
    for row in rows:
        key=row["key"];variant=row["variant"]
        folder="original_result" if key.startswith("original_") else "result"
        with np.load(r/folder/(key+"__"+variant+".npz")) as v:
            T=len(v["q"])-1;ts=np.unique(np.r_[np.arange(0,T+1,4),T])
            names=v["objects"].tolist();subjects=v["terminals"].tolist();nontarget=np.array([j for j in range(len(names)) if j not in subjects and j not in v["receivers"]],int)
            contact=v["finger"][:,subjects,:].any((1,2));grasp=v["grasp"][:,subjects].any(1)
            lift=(v["grasp"][:,subjects]&(v["rise"][:,subjects]>=.025)).any(1)
            wrong=v["grasp"][:,nontarget].any(1)
            def spans(mask):
                edges=np.flatnonzero(np.diff(np.r_[False,mask,False]));return [[int(a),int(b)] for a,b in zip(edges[::2],edges[1::2])]
            events=[spans(v["actions"][:,6]>.5),spans(contact),spans(grasp),spans(lift),spans(wrong),spans(v["clauses"].all(1))]
            tnames=[names[i] for i in subjects]
            q=v["q"][ts,:3].round(4);sub=v["pos"][ts][:,subjects].round(4)
            data[key+"__"+variant]=dict(t=T,ts=ts.tolist(),ee=q.tolist(),objs=sub.tolist(),names=tnames,events=events,
                goal=row["goal"],stage=row.get("stage","fixture instruction"),src=key,best=row.get("minimum_bilateral_surface_mm"),parity=row["observable_exact"],
                first_close=row.get("first_close"),first_hit=row.get("first_target_contact"),first_grasp=row.get("first_target_grasp"),first_lift=row.get("first_target_lift"),
                shift=row["phase"],objects=[{"name":x["target"],"grasp":x["first_grasp"],"lift":x["first_held_lift"],"release":x["first_release_after_lift"]} for x in row.get("per_object",[])])
    stats=d["main"]
    stkeys=("never_within_35mm","near_without_overlapping_sustained_close","near_and_closing_without_grasp","grasped_without_held_lift","lifted_without_placement","placed")
    stages=table(["Nominal replay","Movable-target trials","Missed 35 mm","Near, no close","Near and closing, no grasp","Grasp without held lift","Lift without placement","Placement"],[
        [(k.replace("/normal","")),v["movable"],*[v["stages"].get(t,0) for t in stkeys]] for k,v in stats.items() if k.endswith("normal")])
    contact=table(["Nominal replay","Contacted target","Grasped target","Lifted target ≥25 mm","Released after lift","Grasped distractor only","Median closest bilateral gap"],[
        [k.replace("/normal",""),v["target_contact"],v["target_grasp"],v["target_lift"],v["target_release"],v["wrong_grasp_without_target"],"%.1f mm"%v["min_target_mm_median"]]
        for k,v in stats.items() if k.endswith("normal") and v["movable"]])
    modes=("normal","proximity","midpoint");held=[]
    for variant in modes:
        a=[x for x in rows if x["arm"]=="geometry" and x["group"] in ("long","unseen90") and not x["key"].startswith("original_") and x["variant"]==variant]
        held.append([variant,len(a),*[sum(x[k] for x in a) for k in ("target_contact","target_grasp","target_lift","place","goal")]])
    intervention=table(["Gripper stream","Held-out starts","Target touch","Target grasp","Held lift","Official placement","Terminal task"],held)
    shifts=table(["Compare with recorded gripper","Changed any gripper command","Measured jaw gap changed ≥10 mm","Exact action/physical prefixes","Grasp gains / losses","Lift gains / losses","Placement gains / losses"],[
        [m,sum(x["first_changed"] is not None for x in d["controlled"] if x["variant"]==m),
         sum(x["peak_jaw_gap_change_mm"]>=10 for x in d["controlled"] if x["variant"]==m),
         sum(x["prefix_exact"] for x in d["controlled"] if x["variant"]==m),
         *[str(sum(x[k]>0 for x in d["controlled"] if x["variant"]==m))+" / "+str(sum(x[k]<0 for x in d["controlled"] if x["variant"]==m)) for k in ("target_grasp","target_lift","place")]]
        for m in ("proximity","midpoint")])
    parity=table(["Archive comparison","Trials","Original composite reset","Every robot state","All sampled cameras","Original duration","Original terminal result","All observed fields exact","All fields incl. reset exact"],[
      [label,len(rs),*[sum(x[k] for x in rs) for k in ("reset_exact","states_exact","camera_all_exact","source_duration_exact","terminal_goal_exact","observable_exact","strict_exact")]] for label,rs in (
        ("Cross-host ACT",[x for x in norm if x["key"].startswith("act_")]),("Original-host ACT confirmation",[x for x in norm if x["key"].startswith("original_")]),("π0.5 fixed eight",[x for x in norm if x["arm"]=="pi05"]))])
    gn=stats["geometry/long/normal"];comp=d["controlled"]
    body=Path(__file__).with_name("viewer.html").read_text()
    replaces={"INTRO":f"Across {gn['movable']} replayed long-task ACT trajectories, the geometric policy came within 35 mm of an intended object with both fingerpads on {gn['near35']}. It touched one on {gn['target_contact']}, established a native grasp on {gn['target_grasp']}, lifted one by 25 mm while grasping on {gn['target_lift']}, and placed one on {gn['place']}.",
              "STAGES":stages,"CONTACT":contact,"COUNTER":intervention,"PAIRS":shifts,"PARITY":parity,
              "DATA":json.dumps(data,separators=(",",":")),"THUMBS":json.dumps(thumb,separators=(",",":"))}
    for k,v in replaces.items():body=body.replace("@@"+k+"@@",v)
    (r/"index.html").write_text(body)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("archive",type=Path);build(a.parse_args().archive)
