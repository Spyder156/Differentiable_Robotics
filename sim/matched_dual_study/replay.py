"""Show a real timing disagreement with the learned expert and clock separated."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import rerun as rr
import rerun.blueprint as bp


def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def main(root):
    source=root/"pretrained"
    data=json.loads((source/"native_scores.json").read_text())
    goal={(r["case"],r["mode"]):r["success"] for r in data["rows"]}
    overlap=[c for c in data["fully_paired"] if (source/"crossover"/(c+"_turn_at8.npz")).is_file()
             and (source/"crossover"/(c+"_stock_turn.npz")).is_file()]
    case=next((c for c in overlap if goal[c,"turn"]!=goal[c,"stock"]),None)
    if case is None:return
    out=root/"reader/rollouts";out.mkdir(exist_ok=True)
    modes={"stock":("trials","Released expert · fixed 8"),"turn":("trials","Trained expert · geometric timing"),
           "turn_at8":("crossover","Same trained expert · fixed 8"),"stock_turn":("crossover","Released expert · same geometric clock")}
    repeat=source/"same_process"
    paired={}
    if all((repeat/(case+"_"+m+".npz")).exists() for m in modes):
        modes={m:("same_process",label) for m,(_,label) in modes.items()}
        for baseline,adaptive in (("stock","stock_turn"),("turn_at8","turn")):
            with np.load(repeat/(case+"_"+baseline+".npz")) as left,np.load(repeat/(case+"_"+adaptive+".npz")) as right:
                first=min(set(left["launch"])^set(right["launch"]))
                first=int(first)
                same_actions=np.array_equal(left["a"][:first],right["a"][:first])
                same_state=all(np.array_equal(left[k][:first+1],right[k][:first+1])
                               for k in ("q","physics","camera_hash","wrist_hash"))
                paired[baseline]=dict(first_different_launch=first,exact_controls=same_actions,
                                      exact_previous_states_and_images=same_state,
                                      fixed_goal=bool(left["success"]),adaptive_goal=bool(right["success"]),
                                      fixed_ticks=int(left["steps"]),adaptive_ticks=int(right["steps"]))
                assert same_actions and same_state,(baseline,first)
    def row(view,key):
        return bp.Horizontal(*[view(origin=f"/{m}/{key}",name=label) for m,(_,label) in modes.items()])
    board=bp.Blueprint(bp.Vertical(bp.Tabs(bp.Vertical(row(bp.Spatial2DView,"front"),row(bp.Spatial2DView,"wrist"),name="Actual camera views"),
                                    row(bp.Spatial3DView,"hand"),row(bp.TensorView,"plans"),bp.TextDocumentView(origin="/case",name="Experiment"),active_tab=0),
                                    row(bp.TimeSeriesView,"signals"),row_shares=[4,1.4]),collapse_panels=True)
    stream=rr.RecordingStream("Mecka · Same expert, different clock")
    tmp=out/"matched.part.rrd";dst=out/"matched.rrd"
    stream.save(tmp,default_blueprint=board);stream.send_blueprint(board)
    sources={}
    for m,(folder,_) in modes.items():
        path=source/folder/(case+"_"+m+".npz")
        sources[m]=sha(path)
        with np.load(path) as z:
            task=str(z["instruction"])
            for i,t in enumerate(z["frames"]):
                stream.set_time("control",sequence=int(t))
                stream.log(f"/{m}/front",rr.Image(z["front"][i]))
                stream.log(f"/{m}/wrist",rr.Image(z["wrist"][i]))
                stream.log(f"/{m}/hand/path",rr.LineStrips3D([z["q"][:int(t)+1,:3]],colors=[[35,144,117]],radii=.002))
            ticks=z["launch"]
            for t,plan in zip(ticks,z["plans"]):
                stream.set_time("control",sequence=int(t))
                stream.log(f"/{m}/plans",rr.Tensor(plan,dim_names=["forecast tick","action coordinate"]))
            for name,values in (("new_plan",np.isin(np.arange(len(z["a"])),ticks)),("gripper_command",z["a"][:,6]),
                                ("finger_separation",np.abs(z["q"][:,-2]-z["q"][:,-1]))):
                stream.send_columns(f"/{m}/signals/{name}",indexes=[rr.TimeColumn("control",sequence=np.arange(len(values)))],
                                    columns=rr.Scalars.columns(scalars=values.astype(float)))
            if m in ("turn","stock_turn"):
                scores=z["scores"];use=np.isin(scores[:,0]%16,[6,8])
                stream.send_columns(f"/{m}/signals/turn_score",indexes=[rr.TimeColumn("control",sequence=scores[use,0].astype(int))],
                                    columns=rr.Scalars.columns(scalars=scores[use,1]))
    stream.log("/case",rr.TextDocument(task+"\n\nThe first registered scene where the geometric fine-tune and released expert differed in terminal success. Four independent native LIBERO rollouts start from the same robot state and two images. Each full 16-control block pays for two real plans. Each tensor shows the ten ordered seven-coordinate commands actually issued."),static=True)
    stream.flush();stream.disconnect()
    subprocess.run(["rerun","rrd","verify",str(tmp)],check=True)
    tmp.replace(dst)
    (out/"sources.json").write_text(json.dumps(dict(case=case,source=sources,paired=paired,recording=sha(dst)),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
