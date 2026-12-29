"""Export one inspectable paired plan, measured-feedback controller and original ACT."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as bp


def build(root,dest):
    rows=json.loads((root/"summary.json").read_text())["rows"]
    # Show the most informative outcome class, using the first case in stable ID order.
    rows=sorted(rows,key=lambda r:r["id"])
    discordant=[r for r in rows if r["arms"]["base"]["goal"]!=r["arms"]["live_feedback"]["goal"]]
    case=(discordant or rows)[0]
    arms=("base","live_feedback")
    labels=("Usual queued action","Following own predicted path")
    def pair(view,field,caption):
        return bp.Horizontal(*[view(origin=f"/{arm}/{field}",name=f"{label} · {caption}") for arm,label in zip(arms,labels)])
    layout=bp.Blueprint(bp.Vertical(bp.Tabs(bp.Vertical(pair(bp.Spatial2DView,"exterior","Exterior"),pair(bp.Spatial2DView,"wrist","Wrist")),
                pair(bp.Spatial3DView,"motion","Issued and measured XYZ"),
                pair(bp.TensorView,"command_plan","20 × 7 issued proposal"),active_tab=0),
                pair(bp.TimeSeriesView,"signals","Execution"),row_shares=[4,2]),collapse_panels=True)
    rec=rr.RecordingStream("Mecka · Can ACT follow its own predicted path?")
    dst=dest/"self-tracking.rrd";tmp=dst.with_suffix(".part.rrd")
    rec.save(tmp,default_blueprint=layout);rec.send_blueprint(layout)
    for arm in arms:
        path=root/"rollouts"/(case["id"]+"_"+arm+".npz")
        with np.load(path) as z:
            p="/"+arm
            rec.log(p+"/provenance",rr.TextDocument(f"Case {case['id']}\nNative LIBERO goal {bool(z['success'])}\nPolicy {arm}\nSHA-256 "+hashlib.sha256(path.read_bytes()).hexdigest()),static=True)
            for i,t in enumerate(z["frames"]):
                rec.set_time("control",sequence=int(t))
                for channel,key in (("exterior","rgb"),("wrist","wrist")):rec.log(p+"/"+channel,rr.Image(z[key][i]))
            pos=z["q"][:,:3];age=z["launch"]
            for i,t in enumerate(age):
                rec.set_time("control",sequence=int(t))
                rec.log(p+"/command_plan",rr.Tensor(z["proposal"][i],dim_names=["Command","Motor coordinate"]))
                rec.log(p+"/motion/issued",rr.LineStrips3D([pos[t]+z["xyz_path"][i]],colors=[[13,178,137]],radii=.0018))
            for t in range(len(pos)):
                rec.set_time("control",sequence=t)
                if t%3==0 or t==len(pos)-1:
                    rec.log(p+"/motion/measured",rr.LineStrips3D([pos[max(0,t-24):t+1]],colors=[[223,111,47]],radii=.0018))
                rec.log(p+"/motion/current",rr.Points3D(pos[t:t+1],radii=.003))
            fields=dict(target_held_lift=(z["grasp"]&(z["rise"]>=.025)).astype(float),
                    xyz_prediction_error_mm=np.linalg.norm(z["error"],axis=1)*1000,
                    gripper_command=z["a"][:,6],correction_command_norm=np.linalg.norm(z["a"][:,:3]-z["nominal"][:,:3],axis=1))
            for name,data in fields.items():
                rec.send_columns(p+"/signals/"+name,indexes=[rr.TimeColumn("control",sequence=np.arange(len(data)))],columns=rr.Scalars.columns(scalars=data))
    rec.flush();rec.disconnect()
    subprocess.run(["rerun","rrd","verify",str(tmp)],check=True);tmp.replace(dst)
    (dest/"replay-source.json").write_text(json.dumps(dict(case=case["id"],selection="First outcome discordance in sorted case ID order, or first case if tied.",sha256=hashlib.sha256(dst.read_bytes()).hexdigest()),indent=2)+"\n")


if __name__=="__main__":build(Path(sys.argv[1]),Path(sys.argv[2]))
