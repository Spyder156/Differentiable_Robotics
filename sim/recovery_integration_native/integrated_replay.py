"""Export selected live recovery successes and failures with cameras, action chunks and mixed geometry."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import rerun as rr
import rerun.blueprint as bp

NAMES={"carry":"Ordinary ACT","signed":"Geometric timing","direct":"Direct timing"}

def path(root,rid,arm):
    if arm=="carry":return root/"native/test/sealed"/(rid+"_carry.npz")
    return root/"native/intent/test"/arm/(rid+".npz")

def choose(root):
    ids=[r["id"] for r in json.loads((root/"native/protocol.json").read_text())["rows"] if r["split"]=="test"]
    classes=[("Rescued","Geometric timing succeeds on a start where ordinary ACT fails."),
             ("Interrupted grasp","Ordinary ACT succeeds. Geometric timing interrupts an already held target and fails."),
             ("Direct gate wins","The direct gate finishes a task the geometric gate misses.")]
    choices=[[],[],[]]
    for rid in sorted(ids):
        vals={}
        for arm in NAMES:
            with np.load(path(root,rid,arm)) as d:
                vals[arm]=bool(d["success"])
                if arm=="signed":
                    t=int(d["fork"]);holding=t>=0 and bool(d["truth_grasp"][t,int(d["truth_target"])])
        if vals["signed"] and not vals["carry"]:choices[0].append(rid)
        if vals["carry"] and not vals["signed"] and holding:choices[1].append(rid)
        if vals["direct"] and not vals["signed"]:choices[2].append(rid)
    chosen=[]
    for cls,pool in zip(classes,choices):
        rid=next(r for r in pool if r not in chosen);chosen.append(rid)
    return [(rid,*cls) for rid,cls in zip(chosen,classes)]

def build(root):
    examples=choose(root);out=root/"reader/rollouts";out.mkdir(exist_ok=True)
    source=root/"reader/persistent-option/geometry/index.html"
    raw=source.read_text().split("<script>const D=",1)[1]
    geometry,_=json.JSONDecoder().raw_decode(raw)
    def panel(rid,caption):
        prefix="/"+rid
        def row(view,key):
            return bp.Horizontal(*[view(origin=prefix+"/"+a+"/"+key,name=label) for a,label in NAMES.items()])
        views=bp.Tabs(bp.Vertical(row(bp.Spatial2DView,"exterior"),row(bp.Spatial2DView,"wrist"),name="Exterior and wrist cameras"),
                    row(bp.Spatial3DView,"hand"),row(bp.TensorView,"issued_plan"),row(bp.Spatial3DView,"latent"),
                    bp.TextDocumentView(origin=prefix+"/case",name="Case and interpretation"),active_tab=0)
        return bp.Vertical(views,row(bp.TimeSeriesView,"signals"),name=caption,row_shares=[4,1.6])
    blueprint=bp.Blueprint(bp.Tabs(*[panel(rid,title) for rid,title,_ in examples],active_tab=0),collapse_panels=True)
    record=rr.RecordingStream("Mecka · Learned recovery in a live ACT policy")
    final=out/"integrated-policy.rrd";temp=out/"integrated-policy.part.rrd"
    record.save(temp,default_blueprint=blueprint);record.send_blueprint(blueprint);trace=[]
    for rid,title,description in examples:
        g=geometry["rows"][rid];files={}
        record.log("/"+rid+"/case",rr.TextDocument(g["instruction"]+"\n\n"+description+"\n\nThree actual native policies share the same initial state. The latent view projects 192 dimensions onto the three principal source axes ("+str(round(sum(geometry["variance"]),1))+"% of source variance). Projection is for display. A 20 × 7 tensor is the full policy proposal at its issue tick. The time plot includes evaluated grasp and lift truth, which did not reach the clock."),static=True)
        for arm in NAMES:
            p=path(root,rid,arm);prefix="/"+rid+"/"+arm
            with np.load(p) as d:
                q=d["q"];a=d["a"];ticks=d["frames"];fork=int(d["fork"]);launch=d["launch"];target=int(d["truth_target"])
                files[arm]=dict(goal=bool(d["success"]),switch=fork,sha=hashlib.sha256(p.read_bytes()).hexdigest())
                front,wrist,plans=d["rgb"],d["wrist"],d["proposal"]
                for j,t in enumerate(ticks):
                    record.set_time("control",sequence=int(t))
                    record.log(prefix+"/exterior",rr.Image(front[j]));record.log(prefix+"/wrist",rr.Image(wrist[j]))
                for t in range(0,len(q),3):
                    record.set_time("control",sequence=t)
                    record.log(prefix+"/hand/measured",rr.LineStrips3D([q[max(0,t-29):t+1,:3]],colors=[[230,126,62]],radii=.002))
                    record.log(prefix+"/hand/current",rr.Points3D(q[t:t+1,:3],radii=.004))
                for j,t in enumerate(launch):
                    record.set_time("control",sequence=int(t));record.log(prefix+"/issued_plan",rr.Tensor(plans[j],dim_names=["Future control","Motor coordinate"]))
                grasp=d["truth_grasp"][:,target];rise=d["truth_rise"][:,target]
                active=np.arange(len(a))>=fork if fork>=0 else np.zeros(len(a),bool)
                streams=dict(gripper_command=a[:,6],recovery_active=active,target_held=grasp,target_held_above_25mm=grasp&(rise>=.025))
                for k,v in streams.items():
                    record.send_columns(prefix+"/signals/"+k,indexes=[rr.TimeColumn("control",sequence=np.arange(len(v)))],
                                         columns=rr.Scalars.columns(scalars=v.astype(float)))
                for stage in g["stages"].values():
                    if arm=="carry":xyz=stage["original"]
                    else:
                        head=stage["families"]["learned_option"][arm]
                        if not head["live_reached"]:continue
                        xyz=head["xyz"]
                    xyz=np.asarray(xyz)
                    for j,frame in enumerate(stage["frames"]):
                        record.set_time("control",sequence=frame["tick"])
                        record.log(prefix+"/latent/window",rr.LineStrips3D([xyz[:j+1]],colors=[[38,157,132]],radii=.04))
                        record.log(prefix+"/latent/current",rr.Points3D(xyz[j:j+1],radii=.12))
                    if arm!="carry":
                        record.log(prefix+"/signals/gate_utility",rr.Scalars(head["ensemble"]))
        trace.append(dict(case=rid,selection=title,description=description,files=files))
    record.flush();record.disconnect();subprocess.run(["rerun","rrd","verify",str(temp)],check=True);temp.replace(final)
    (out/"integrated-policy.json").write_text(json.dumps(dict(cases=trace,geometry_sha=hashlib.sha256(source.read_bytes()).hexdigest(),
         artifact_sha=hashlib.sha256(final.read_bytes()).hexdigest()),indent=2)+"\n")
    print(final,final.stat().st_size)

if __name__=="__main__":build(Path(sys.argv[1]))
